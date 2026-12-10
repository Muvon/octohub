// Exercises pool creation, blocking admin calls on the HTTP runtime and pool destruction on SIGTERM.
#![cfg(unix)]

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{net::SocketAddr, process::Stdio, time::Duration};
use tokio::{
	io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
	net::TcpStream,
	process::Command,
	time::timeout,
};

async fn request(addr: SocketAddr, method: &str, path: &str, bearer: &str, body: &str) -> Result<(u16, Value)> {
	let mut socket = TcpStream::connect(addr).await?;
	let head = format!(
		"{method} {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer {bearer}\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
		body.len()
	);
	socket.write_all(head.as_bytes()).await?;
	socket.write_all(body.as_bytes()).await?;
	let mut response = String::new();
	socket.read_to_string(&mut response).await?;
	let (head, body) = response.split_once("\r\n\r\n").context("incomplete HTTP response")?;
	let code = head
		.split_ascii_whitespace()
		.nth(1)
		.context("missing HTTP status")?
		.parse()?;
	Ok((code, serde_json::from_str(body)?))
}

#[tokio::test]
#[ignore = "requires a disposable PostgreSQL database in OCTOHUB_TEST_POSTGRES_URL"]
async fn postgres_server_handles_new_keys_and_drains_on_sigterm() -> Result<()> {
	timeout(Duration::from_secs(30), exercise_server()).await??;
	Ok(())
}

async fn exercise_server() -> Result<()> {
	let master = uuid::Uuid::new_v4().to_string();
	let mut child = Command::new(env!("CARGO_BIN_EXE_octohub"))
		.args(["--config", "octohub.toml", "--bind", "127.0.0.1:0"])
		.env("OCTOHUB_DB_URL", std::env::var("OCTOHUB_TEST_POSTGRES_URL")?)
		.env("OCTOHUB_MASTER_KEY", &master)
		.env("OCTOHUB_METRICS_ENABLED", "false")
		.env("OCTOHUB_LOG_FORMAT", "json")
		.env("OCTOHUB_LOG_LEVEL", "info")
		.env_remove("OCTOHUB_CREDENTIALS_KEY")
		.stdout(Stdio::piped())
		.kill_on_drop(true)
		.spawn()?;
	let mut output = BufReader::new(child.stdout.take().context("missing OctoHub stdout")?).lines();
	let addr = loop {
		let line = output.next_line().await?.context("OctoHub exited before listening")?;
		let event: Value = serde_json::from_str(&line)?;
		if event["message"] == "octohub starting" {
			break event["bind"].as_str().context("startup address missing")?.parse()?;
		}
	};
	let logs = tokio::spawn(async move {
		while output.next_line().await?.is_some() {}
		Ok::<_, std::io::Error>(())
	});
	let owner = uuid::Uuid::new_v4().to_string();
	let expiry = std::time::SystemTime::now()
		.duration_since(std::time::UNIX_EPOCH)?
		.as_secs()
		+ 300;
	let (code, key) = request(
		addr,
		"POST",
		"/v1/admin/keys",
		&master,
		&json!({"name":"pg-http","owner":owner,"allowed_models":["auto"],"expires_at":expiry}).to_string(),
	)
	.await?;
	assert_eq!(code, 201);
	assert_eq!(key["expires_at"], expiry);
	let bearer = key["key"].as_str().context("missing bearer")?;
	let id = key["id"].as_i64().context("missing key ID")?;
	let owner_map = format!("/v1/admin/owners/{owner}/auto");
	assert_eq!(
		request(addr, "PUT", &owner_map, &master, r#"{"map":{"chat":"test"}}"#)
			.await?
			.0,
		200
	);
	assert_eq!(
		request(addr, "GET", &owner_map, &master, "").await?.1["map"],
		json!({"chat":"test"})
	);
	assert_eq!(request(addr, "POST", "/v1/completions", bearer, "{").await?.0, 400);
	assert_eq!(
		request(addr, "POST", &format!("/v1/admin/keys/{id}/revoke"), &master, "")
			.await?
			.0,
		200
	);
	assert_eq!(request(addr, "POST", "/v1/completions", bearer, "{").await?.0, 401);
	let pid = child.id().context("server already exited")?;
	ensure!(
		Command::new("kill")
			.args(["-TERM", &pid.to_string()])
			.status()
			.await?
			.success(),
		"could not signal server"
	);
	ensure!(child.wait().await?.success(), "server failed during shutdown");
	logs.await??;
	Ok(())
}
