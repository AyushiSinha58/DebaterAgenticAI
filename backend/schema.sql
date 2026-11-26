CREATE DATABASE IF NOT EXISTS debate_app;
USE debate_app;

CREATE TABLE IF NOT EXISTS debates (
    id INT AUTO_INCREMENT PRIMARY KEY,
    topic VARCHAR(255) NOT NULL,
    ai_side VARCHAR(10) NOT NULL,          -- 'for' or 'against'
    status VARCHAR(20) NOT NULL DEFAULT 'active',   -- active / finished
    verdict VARCHAR(10) NULL,              -- 'user' / 'ai' / 'tie'
    judge_json TEXT NULL,                  -- full rubric scores from the judge
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS turns (
    id INT AUTO_INCREMENT PRIMARY KEY,
    debate_id INT NOT NULL,
    turn_number INT NOT NULL,              -- 1..5, shared by the user message and AI reply
    phase VARCHAR(20) NOT NULL,            -- opening / rebuttal / closing
    speaker VARCHAR(10) NOT NULL,          -- 'user' or 'ai'
    message TEXT NOT NULL,
    meta TEXT NULL,             -- JSON: citations with verified flags, unresolved problems, steps, rejections
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (debate_id) REFERENCES debates(id)
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id INT AUTO_INCREMENT PRIMARY KEY,
    debate_id INT NOT NULL,
    turn_number INT NULL,                  -- NULL for the judge call
    purpose VARCHAR(20) NOT NULL,          -- 'turn' or 'judge'
    model VARCHAR(64) NOT NULL,
    prompt MEDIUMTEXT NOT NULL,            -- system prompt + messages as JSON
    response MEDIUMTEXT NULL,
    latency_ms INT NULL,
    input_tokens INT NULL,
    output_tokens INT NULL,
    cost_usd DECIMAL(10,6) NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (debate_id) REFERENCES debates(id)
);

CREATE TABLE IF NOT EXISTS tool_calls (
    id INT AUTO_INCREMENT PRIMARY KEY,
    debate_id INT NOT NULL,
    turn_number INT NOT NULL,
    tool VARCHAR(32) NOT NULL,             -- search_web, fetch_page, verify_quote, recall_state or submit_reply
    args TEXT NOT NULL,                    -- JSON
    args_hash CHAR(64) NOT NULL,           -- sha256 of tool + args, used for the replay cache
    result MEDIUMTEXT NULL,
    cached TINYINT NOT NULL DEFAULT 0,     -- 1 = result reused from an earlier call
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_tool_hash (tool, args_hash),
    FOREIGN KEY (debate_id) REFERENCES debates(id)
);