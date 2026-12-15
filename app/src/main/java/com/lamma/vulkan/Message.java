package com.lamma.vulkan;

/** A single chat message. */
public class Message {
    public final String id;
    public final String content;
    public final boolean isUser;

    public Message(String id, String content, boolean isUser) {
        this.id = id;
        this.content = content;
        this.isUser = isUser;
    }

    /** Returns a copy with new content (immutable update for streaming). */
    public Message withContent(String newContent) {
        return new Message(id, newContent, isUser);
    }
}
