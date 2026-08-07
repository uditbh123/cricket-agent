import { useRef, useEffect } from "react"  // ← FIXED: Added missing imports
import ChatMessage from "./ChatMessage"

function ChatWindow({ messages, isLoading }) {
  const lastMessageRef = useRef(null)
  const scrollContainerRef = useRef(null)

  useEffect(() => {
    // Scroll only the container, not the window
    if (scrollContainerRef.current) {
      scrollContainerRef.current.scrollTop = scrollContainerRef.current.scrollHeight
    }
  }, [messages])

  if (messages.length === 0) {
    return (
      <div className="empty-state">
        <div className="empty-logo" />
        <h2>What do you want to know?</h2>
        <p>Ask me anything about cricket — players, records, rules, history</p>
      </div>
    )
  }

  const lastMessage = messages[messages.length - 1]
  const showTyping = isLoading && lastMessage?.role === "user"

  return (
    <div className="chat-window" ref={scrollContainerRef}>
      {messages.map((message, idx) => (
        <div
          key={message.id}
          ref={idx === messages.length - 1 ? lastMessageRef : null}
        >
          <ChatMessage message={message} />
        </div>
      ))}

      {showTyping && (
        <div className="typing-wrap">
          <div className="typing-indicator">
            <span />
            <span />
            <span />
          </div>
        </div>
      )}
    </div>
  )
}

export default ChatWindow