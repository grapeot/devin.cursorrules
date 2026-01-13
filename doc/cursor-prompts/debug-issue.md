# Debug Issue Prompt

Systematic approach for debugging issues.

## Information Gathering

1. **What is the expected behavior?**
2. **What is the actual behavior?**
3. **Can you reproduce it consistently?**
4. **When did it start happening?**
5. **What changed recently?**

## Investigation Steps

### 1. Reproduce the Issue

```bash
# Check recent commits
git log --oneline -20

# Check if issue exists on main
git stash && git checkout main
# test
git checkout - && git stash pop
```

### 2. Gather Evidence

```ruby
# Add temporary logging (remove before commit!)
CustomLogger.logger.info { "[DEBUG] variable_name: #{variable.inspect}" }

# Check Rails console
rails c
> Model.find(id).attributes
> Model.where(condition: true).explain
```

### 3. Check Audit Trail

```ruby
# PaperTrail versions (12 months of history)
item.versions.last(5).each do |v|
  puts "#{v.created_at}: #{v.changeset}"
end
```

### 4. Database Investigation

```ruby
# Check data state
Model.where(problematic_condition: true).count
Model.where(problematic_condition: true).limit(5).pluck(:id, :relevant_field)

# Check for data inconsistencies
Model.left_joins(:association).where(associations: { id: nil })
```

### 5. Check Logs

```bash
# Local logs
tail -f log/development.log | grep "pattern"

# Check for errors
grep -i "error\|exception" log/development.log | tail -20
```

## Common Issues

### Race Conditions
- Look for callbacks that run on every update
- Check for jobs that might not have completed
- Consider adding guards: `return if condition`

### N+1 Queries
```ruby
# Find in logs
grep "SELECT.*FROM" log/development.log | sort | uniq -c | sort -rn
```

### Callback Side Effects
```ruby
# List all callbacks on a model
Model.new.send(:_run_callbacks, :save)
```

## Hypothesis Testing

For each hypothesis:
1. State the hypothesis clearly
2. Design a test to prove/disprove it
3. Run the test
4. Document the result

```markdown
### Hypothesis 1: [Description]
**Test**: [What you did]
**Result**: [What happened]
**Conclusion**: [Proven/Disproven/Needs more investigation]
```

## Fix Verification

1. Write a failing test that reproduces the bug
2. Implement the fix
3. Verify the test passes
4. Check for regression in related tests
5. Manual testing if applicable

## Before Closing

- [ ] Root cause identified and documented
- [ ] Fix tested thoroughly
- [ ] Related areas checked for similar issues
- [ ] Documentation/comments added if complex
- [ ] Logging removed (or converted to permanent if valuable)
