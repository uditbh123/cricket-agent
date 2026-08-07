import { useState } from "react"
import ReactMarkdown from "react-markdown"

function ChatMessage({ message }) {
  const [showSources, setShowSources] = useState(false)
  const [copied, setCopied] = useState(false)

  const handleCopy = () => {
    navigator.clipboard.writeText(message.content)
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  if (message.role === "user") {
    return (
      <div className="message-group user">
        <span className="message-label">You</span>
        <div className="user-bubble">{message.content}</div>
      </div>
    )
  }

  return (
    <div className="message-group assistant">
      <span className="message-label">Cricket Agent</span>

      {message.isError ? (
        <div className="error-bubble">{message.content}</div>
      ) : (
        <div className="assistant-bubble">
          <div className="md-content">
            <ReactMarkdown>{message.content}</ReactMarkdown>
          </div>
          {message.isStreaming && <span className="streaming-cursor" />}
        </div>
      )}

      {!message.isStreaming && !message.isError && (
        <>
          <div className="message-actions">
            <button
              className={`action-btn ${copied ? "copied" : ""}`}
              onClick={handleCopy}
            >
              {copied ? "✓ Copied" : "Copy"}
            </button>

            {message.sources?.length > 0 && (
              <button
                className="sources-toggle"
                onClick={() => setShowSources(v => !v)}
              >
                {showSources
                  ? "Hide sources"
                  : `${message.sources.length} sources`}
              </button>
            )}
          </div>

          {showSources && message.sources?.length > 0 && (
            <div className="sources-panel">
              <div className="sources-panel-header">Sources used</div>
              {message.sources.map((source, i) => (
                <div key={i} className="source-item">
                  <div className="source-title">
                    {source.url ? (
                      <a
                        href={source.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        style={{ color: "#8ab4f8", textDecoration: "none" }}
                      >
                        {source.title || "Wikipedia"}
                      </a>
                    ) : (
                      source.title || "Unknown source"
                    )}
                  </div>
                  <div className="source-text" style={{ marginTop: 4, opacity: 0.8 }}>
                    {source.text?.length > 200
                      ? source.text.slice(0, 200) + "…"
                      : source.text}
                  </div>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  )
}

export default ChatMessage