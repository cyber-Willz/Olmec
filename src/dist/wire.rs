//! Authenticated, encrypted framing for the cluster protocol.
//!
//! Every frame is `u32 length || AEAD(XChaCha20-Poly1305)` under a key derived from the shared cluster
//! secret. The AAD binds direction, a per-frame sequence number and a fresh per-connection challenge
//! the server sends first, so frames cannot be altered, reordered, dropped, reflected, or replayed from
//! an earlier connection. This authenticates peers by possession of the secret and hides payloads on
//! the wire; it gives no forward secrecy and no per-node identity (use mTLS / a private network when
//! workers are mutually untrusted — quorum execution is the defence against a faulty worker).

use crate::error::{invalid, Error, Result};
use nexgraph::crypto::Keyring;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

const MAX_FRAME: usize = 64 << 20;

#[derive(Clone, Debug, PartialEq)]
pub struct Msg {
    pub op: String,
    pub f: Vec<String>,
}

impl Msg {
    pub fn new(op: &str, f: Vec<String>) -> Msg {
        Msg { op: op.to_string(), f }
    }
    pub fn encode(&self) -> Vec<u8> {
        let mut o = Vec::new();
        let put = |o: &mut Vec<u8>, s: &str| {
            o.extend_from_slice(&(s.len() as u32).to_le_bytes());
            o.extend_from_slice(s.as_bytes());
        };
        put(&mut o, &self.op);
        o.extend_from_slice(&(self.f.len() as u32).to_le_bytes());
        for s in &self.f {
            put(&mut o, s);
        }
        o
    }
    pub fn decode(b: &[u8]) -> Result<Msg> {
        struct Cur<'a>(&'a [u8], usize);
        impl<'a> Cur<'a> {
            fn take(&mut self, n: usize) -> Result<&'a [u8]> {
                let end = self.1.checked_add(n).ok_or_else(|| Error::Invalid("overflow".into()))?;
                let s = self.0.get(self.1..end).ok_or_else(|| Error::Invalid("truncated message".into()))?;
                self.1 = end;
                Ok(s)
            }
            fn u32(&mut self) -> Result<usize> {
                Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
            }
            fn string(&mut self) -> Result<String> {
                let n = self.u32()?;
                String::from_utf8(self.take(n)?.to_vec()).map_err(|_| Error::Invalid("non-utf8 field".into()))
            }
        }
        let mut c = Cur(b, 0);
        let op = c.string()?;
        let n = c.u32()?;
        if n > 1 << 20 {
            return invalid("too many fields");
        }
        let mut f = Vec::with_capacity(n.min(1024));
        for _ in 0..n {
            f.push(c.string()?);
        }
        Ok(Msg { op, f })
    }
}

pub struct Channel {
    s: TcpStream,
    ring: Keyring,
    challenge: [u8; 16],
    send_seq: u64,
    recv_seq: u64,
    /// true on the connecting side (affects direction tags).
    client: bool,
}

fn aad(dir: u8, seq: u64, ch: &[u8; 16]) -> Vec<u8> {
    let mut a = b"aios-dist-v1".to_vec();
    a.push(dir);
    a.extend_from_slice(&seq.to_le_bytes());
    a.extend_from_slice(ch);
    a
}

impl Channel {
    fn setup(s: &TcpStream, io_timeout: Duration) -> Result<()> {
        s.set_read_timeout(Some(io_timeout))?;
        s.set_write_timeout(Some(io_timeout))?;
        s.set_nodelay(true).ok();
        Ok(())
    }

    /// Server side: send a fresh challenge.
    pub fn accept(mut s: TcpStream, ring: Keyring, io_timeout: Duration) -> Result<Channel> {
        Channel::setup(&s, io_timeout)?;
        let mut ch = [0u8; 16];
        getrandom_fill(&mut ch)?;
        s.write_all(&ch)?;
        Ok(Channel { s, ring, challenge: ch, send_seq: 0, recv_seq: 0, client: false })
    }

    /// Client side: read the server's challenge.
    pub fn connect(addr: &str, ring: Keyring, io_timeout: Duration) -> Result<Channel> {
        let mut s = TcpStream::connect(addr)?;
        Channel::setup(&s, io_timeout)?;
        let mut ch = [0u8; 16];
        s.read_exact(&mut ch)?;
        Ok(Channel { s, ring, challenge: ch, send_seq: 0, recv_seq: 0, client: true })
    }

    pub fn set_timeout(&self, d: Duration) {
        self.s.set_read_timeout(Some(d)).ok();
    }

    pub fn send(&mut self, m: &Msg) -> Result<()> {
        let dir = if self.client { 1 } else { 2 };
        let blob = self.ring.seal(&aad(dir, self.send_seq, &self.challenge), &m.encode())?;
        if blob.len() > MAX_FRAME {
            return invalid("frame too large");
        }
        self.send_seq += 1;
        self.s.write_all(&(blob.len() as u32).to_le_bytes())?;
        self.s.write_all(&blob)?;
        Ok(())
    }

    pub fn recv(&mut self) -> Result<Msg> {
        let mut l = [0u8; 4];
        self.s.read_exact(&mut l)?;
        let n = u32::from_le_bytes(l) as usize;
        if n > MAX_FRAME {
            return invalid("frame too large");
        }
        let mut blob = vec![0u8; n];
        self.s.read_exact(&mut blob)?;
        let dir = if self.client { 2 } else { 1 };
        let plain = self.ring.open(&aad(dir, self.recv_seq, &self.challenge), &blob).map_err(|_| Error::Invalid("frame failed authentication".into()))?;
        self.recv_seq += 1;
        Msg::decode(&plain)
    }

    pub fn call(&mut self, m: &Msg) -> Result<Msg> {
        self.send(m)?;
        self.recv()
    }
}

fn getrandom_fill(b: &mut [u8]) -> Result<()> {
    // nexgraph already depends on a CSPRNG; reuse it through a throwaway seal nonce would be indirect, so read the OS source.
    let mut f = std::fs::File::open("/dev/urandom")?;
    f.read_exact(b)?;
    Ok(())
}

pub fn ring_from_secret(secret: &str) -> Result<Keyring> {
    Ok(Keyring::from_master(secret.as_bytes(), 1, "aios-cluster-v1")?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn msg_roundtrip_and_truncation() {
        let m = Msg::new("x", vec!["a".into(), "".into(), "héllo\nworld".into()]);
        assert_eq!(Msg::decode(&m.encode()).unwrap(), m);
        let e = m.encode();
        assert!(Msg::decode(&e[..e.len() - 1]).is_err());
    }

    fn pair(secret_c: &str, secret_s: &str) -> (Result<Channel>, std::thread::JoinHandle<Result<Msg>>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let rs = ring_from_secret(secret_s).unwrap();
        let h = std::thread::spawn(move || {
            let (s, _) = l.accept().unwrap();
            let mut ch = Channel::accept(s, rs, Duration::from_secs(2))?;
            let m = ch.recv()?;
            ch.send(&Msg::new("echo", m.f.clone()))?;
            Ok(m)
        });
        (Channel::connect(&addr, ring_from_secret(secret_c).unwrap(), Duration::from_secs(2)), h)
    }

    const A: &str = "0123456789abcdef0123456789abcdef-A";
    const B: &str = "0123456789abcdef0123456789abcdef-B";

    #[test]
    fn same_secret_talks_wrong_secret_is_rejected() {
        let (c, h) = pair(A, A);
        let mut c = c.unwrap();
        assert_eq!(c.call(&Msg::new("hi", vec!["1".into()])).unwrap().f, vec!["1".to_string()]);
        assert!(h.join().unwrap().is_ok());
        let (c, h) = pair(A, B);
        let mut c = c.unwrap();
        assert!(c.call(&Msg::new("hi", vec![])).is_err());
        assert!(h.join().unwrap().is_err());
    }

    #[test]
    fn a_recorded_session_cannot_be_replayed_on_a_new_connection() {
        // capture a valid first frame from connection 1, replay it on connection 2 (different challenge)
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let ring = || ring_from_secret(A).unwrap();
        let h = std::thread::spawn(move || {
            let mut results = Vec::new();
            for _ in 0..2 {
                let (s, _) = l.accept().unwrap();
                let mut ch = Channel::accept(s, ring(), Duration::from_secs(2)).unwrap();
                results.push(ch.recv().is_ok());
            }
            results
        });
        // connection 1: legit client; also record the raw bytes it sends
        let mut s1 = TcpStream::connect(&addr).unwrap();
        let mut chal = [0u8; 16];
        s1.read_exact(&mut chal).unwrap();
        let blob = ring().seal(&aad(1, 0, &chal), &Msg::new("pull", vec![]).encode()).unwrap();
        let mut frame = (blob.len() as u32).to_le_bytes().to_vec();
        frame.extend_from_slice(&blob);
        s1.write_all(&frame).unwrap();
        drop(s1);
        // connection 2: replay the same bytes
        let mut s2 = TcpStream::connect(&addr).unwrap();
        s2.read_exact(&mut chal).unwrap();
        s2.write_all(&frame).unwrap();
        assert_eq!(h.join().unwrap(), vec![true, false]);
    }
}
