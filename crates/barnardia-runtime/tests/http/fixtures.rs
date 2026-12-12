use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;
use std::time::Duration;

use barnardia_core::{Candidate, DealSchedule};
use barnardia_runtime::{HttpConfig, HttpRanker};

pub(super) fn server(response: &'static str, status: &'static str) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut bytes = [0; 8192];
        let _ = socket.read(&mut bytes);
        write!(socket, "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\nContent-Type: application/json\r\n\r\n{response}", response.len()).unwrap();
    });
    format!("http://{addr}/v1")
}

pub(super) fn ranker(url: String) -> HttpRanker {
    ranker_with_timeout(url, Duration::from_secs(2))
}

pub(super) fn ranker_with_timeout(url: String, timeout: Duration) -> HttpRanker {
    HttpRanker::new(HttpConfig {
        base_url: url,
        model: "test".into(),
        api_key: None,
        timeout,
        max_tokens: 128,
        max_response_bytes: 1_048_576,
        structured: true,
        best_effort: false,
    })
    .unwrap()
}

pub(super) fn schedule() -> DealSchedule {
    DealSchedule::new(
        vec![
            Candidate {
                id: "external-a".into(),
                text: "A".into(),
            },
            Candidate {
                id: "external-b".into(),
                text: "B".into(),
            },
        ],
        10,
        1,
        2,
    )
    .unwrap()
}
