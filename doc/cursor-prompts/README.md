# Cursor Prompt Templates

This directory contains reusable prompt templates for common development workflows. Reference them using `@doc/cursor-prompts/filename.md` in your Cursor conversations.

## Available Prompts

| Prompt | Purpose |
|--------|---------|
| `commit-push-pr.md` | Standard commit, push, and PR creation workflow |
| `write-test.md` | Guidelines for writing minitest tests |
| `review-code.md` | Code review checklist and approach |
| `debug-issue.md` | Systematic debugging workflow |
| `add-feature-toggle.md` | Adding and testing feature toggles |
| `plan-task.md` | Planning complex tasks before implementation |

## Usage

Include a prompt at the start of your conversation:
```
@doc/cursor-prompts/commit-push-pr.md
Ready to create PR for the video duplication fix
```

Or reference multiple prompts:
```
@doc/cursor-prompts/write-test.md
Please write tests for the new VideosCopyJob guard
```

## Adding New Prompts

When you find yourself repeating the same instructions across conversations, create a new prompt template:

1. Create a new `.md` file in this directory
2. Include clear, actionable steps
3. Reference existing wisdom files where appropriate
4. Add it to this README
