# Spec Delta

## Purpose

Give students practice that tests their requested skill at an appropriate level and preserve their current work when the catalog has no suitable exercise.

## ADDED Requirements

### Requirement: Match the skill in the actual exercise
For a specific practice request in chat, the mentor SHALL select a task whose statement and constraints require the requested operation or distinction. A title, topic tag or possible solution technique alone MUST NOT qualify a task. An explicit current request takes precedence over unrelated profile history.

#### Scenario: An ordinal position is supplied
- **WHEN** a beginner asks to retrieve a list element by its ordinal position and the available statements include direct retrieval and a middle-value uniqueness test
- **THEN** the mentor selects direct retrieval, leaving out the task requiring a frequency check.

#### Scenario: Dictionary use is optional
- **WHEN** the student asks to practice the difference between a list position and a dictionary key
- **THEN** an exercise requiring both interpretations qualifies
- **AND** a two-sum exercise solvable by enumerating pairs of indices is ineligible even if tagged for hash tables.

#### Scenario: The exercise must expose a previous mistake
- **GIVEN** the student previously initialized a maximum to zero and failed on all-negative input
- **WHEN** they request simple practice on that skill from their profile
- **THEN** the selected exercise must permit an all-negative numeric list on which that mistake gives the wrong answer
- **AND** a task requiring string conversion and yielding only nonnegative candidates is ineligible.

### Requirement: Respect relative difficulty
When a student asks for an easier or harder exercise, the mentor SHALL compare what the student must do with the previous exercise and the student's stated difficulty. A change of story, title or optional extension alone MUST NOT count as a change in difficulty.

#### Scenario: The student asks to sum all numbers
- **GIVEN** a beginner overwhelmed by indexing, divisibility and squaring asks for a simpler task summing every list item
- **WHEN** a plain total and a sum restricted to unique elements are available
- **THEN** the mentor selects the plain total, preserving repeated values as ordinary inputs.

#### Scenario: The student requests a harder dictionary exercise
- **WHEN** the student requests a harder task after working with frequency counts
- **THEN** an eligible task requires an identifiable additional reasoning step on the same skill
- **AND** an optional Unicode extension alone does not establish that the required problem is harder.

### Requirement: Preserve source integrity and student privacy
The mentor SHALL use the public source statement for the selected task, preserving its requirements, examples and constraints in the Russian presentation. It MUST keep student details, dialogue, submissions and profile observations out of catalog requests.

#### Scenario: A misleading match precedes a suitable candidate
- **WHEN** the first candidate has a promising title but its statement requires an unrelated skill and a later eligible candidate fits
- **THEN** the student receives the later task with its original semantics and no supplied solution
- **AND** the published and active tasks refer to that same source, with a fresh hint budget and no previous submission.

#### Scenario: Search results include unusable entries
- **WHEN** the catalog or ranking includes a paid, inaccessible, unrelated, wrong-difficulty, previously active or invented entry
- **THEN** none of those entries can be published
- **AND** the external service receives only public search parameters and task identifiers.

### Requirement: Keep the current lesson when no suitable task is available
If no eligible candidate can be verified, the mentor SHALL decline the replacement, offer a focused clarification or a small discussion example, and preserve the ongoing lesson. It MUST NOT invent a provider task or remove requirements to make a task appear suitable.

#### Scenario: All candidates miss the skill
- **GIVEN** an active assignment with a submitted attempt and two hints
- **WHEN** every available replacement adds an excluded prerequisite or can be solved without practicing the requested distinction
- **THEN** the reply explains that a matching exercise was unavailable and offers a way to continue
- **AND** the current assignment, submission, pending work, stage and hint count are preserved
- **AND** any independently grounded observation from the request is retained once and the next eligible hint still belongs to the original attempt.

#### Scenario: The provider is unavailable
- **WHEN** a configuration or transport failure prevents retrieving practice
- **THEN** the failure stays distinguishable from a successful search with no match and no substitute assignment is created.
