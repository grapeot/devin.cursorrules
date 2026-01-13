# Code Review Prompt

Use this checklist when reviewing code changes.

## Quick Checks

- [ ] Does the code follow existing patterns in the codebase?
- [ ] Are there any obvious bugs or edge cases not handled?
- [ ] Is the code readable and self-documenting?
- [ ] Are there any security concerns?

## Rails-Specific

- [ ] N+1 queries addressed? (Use `includes`, `preload`, `eager_load`)
- [ ] Proper use of transactions where needed?
- [ ] Callbacks have appropriate conditions?
- [ ] Strong parameters used correctly?
- [ ] Proper error handling?

## Style (RuboCop)

- [ ] Line length under 100 characters
- [ ] Proper method/hash alignment
- [ ] No `puts` or `Rails.logger` (use `CustomLogger.logger`)
- [ ] No direct `Flipper` calls (use `FeatureToggle`)
- [ ] Empty lines before assertions in tests

## Testing

- [ ] Tests cover the happy path?
- [ ] Tests cover edge cases and error conditions?
- [ ] Tests are isolated (no dependencies on order)?
- [ ] Mocks/stubs used appropriately?

## Performance

- [ ] Database queries are efficient?
- [ ] No unnecessary loops or iterations?
- [ ] Caching considered where appropriate?
- [ ] Background jobs for heavy operations?

## Security

- [ ] User input validated/sanitized?
- [ ] Authorization checks in place?
- [ ] No sensitive data in logs?
- [ ] CSRF protection maintained?

## Documentation

- [ ] Complex logic has explanatory comments?
- [ ] Public APIs documented?
- [ ] README updated if needed?

## Questions to Ask

1. "What happens if X is nil/empty/invalid?"
2. "How does this behave under concurrent requests?"
3. "What's the impact on existing data?"
4. "Is there a simpler way to achieve this?"
