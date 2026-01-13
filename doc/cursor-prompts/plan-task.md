# Plan Task Prompt

Use this when starting a new complex task. Switch to Plan mode first.

## Before Coding

1. **Understand the requirement fully**
   - What is the expected outcome?
   - What are the edge cases?
   - What could go wrong?

2. **Explore the codebase**
   - Find similar patterns in existing code
   - Understand related models/services
   - Check for existing tests to understand behavior

3. **Identify affected areas**
   - Models that need changes
   - Controllers/views affected
   - Background jobs impacted
   - Tests that need updating

## Planning Template

Use SCRATCHPAD.md to document:

```markdown
# [Task Name]

## Task
[Brief description of what needs to be done]

## Context
[Background information, Jira ticket, related discussions]

## Approach
[Proposed implementation strategy]

## Steps
[ ] Step 1 - [Description]
[ ] Step 2 - [Description]
[ ] Step 3 - [Description]

## Questions/Concerns
- [Any uncertainties to clarify]

## Testing Strategy
- [How to verify the changes work]
```

## Key Questions

Before implementing, answer:

1. **Is this the simplest solution?**
   - Avoid over-engineering
   - Don't add features not requested
   - Follow DRY but don't abstract prematurely

2. **What's the impact on existing functionality?**
   - Run existing tests
   - Check for callbacks that might trigger
   - Consider data migration needs

3. **How will this be tested?**
   - Unit tests for models/services
   - Integration tests for workflows
   - Manual testing checklist

4. **Is this reversible?**
   - Can we feature toggle it?
   - What's the rollback plan?

## Approval Checkpoint

Before switching to implementation mode:

- [ ] Plan documented in SCRATCHPAD.md
- [ ] Approach reviewed with user (if complex)
- [ ] Testing strategy defined
- [ ] Edge cases identified

## Reference

From Boris Cherny (Claude Code creator):
> "Most sessions start in Plan mode. If my goal is to write a Pull Request, I will use Plan mode, and go back and forth with Claude until I like its plan. From there, I switch into auto-accept edits mode and Claude can usually 1-shot it. A good plan is really important!"
