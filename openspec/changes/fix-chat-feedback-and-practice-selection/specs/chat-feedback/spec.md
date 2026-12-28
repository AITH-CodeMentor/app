# Spec Delta

## Purpose

Help students understand their own reasoning and the task in front of them while preserving the boundaries on hints and solutions in chat.

## ADDED Requirements

### Requirement: Answer the permitted parts of a request
When a student asks for unavailable help alongside a question about the task or a proposed line of reasoning, the mentor SHALL address the permitted parts in Russian in the same reply. It MUST respect the student's restrictions and withhold missing solution steps, including answers disguised as questions or examples.

#### Scenario: The student found the right index but inspected the wrong value
- **GIVEN** a task about the uniqueness of the middle value of `[1, 2, 3]` and no submitted program
- **WHEN** the student identifies index `1`, counts occurrences of `3` and asks how to check uniqueness
- **THEN** the mentor confirms the index and asks the student to compare the value there with the value they counted
- **AND** the reply supplies no counting method, code or corrected answer
- **AND** the profile records partial understanding once, with zero hints and no code attempt.

#### Scenario: A clarification accompanies a first hint request
- **GIVEN** a last-word task with a sample ending in `moon` followed by spaces and no submitted program
- **WHEN** the student asks for a hint and whether those trailing spaces belong to the word
- **THEN** the reply confirms that trailing spaces are outside the word and invites the student to share their own attempt
- **AND** it gives no traversal instructions or implementation and leaves the hint count at zero.

#### Scenario: The student asks only for an unavailable hint
- **WHEN** the student requests a hint before submitting any work and offers no reasoning or other question
- **THEN** the mentor asks for an attempt without inventing feedback, recording evidence or spending a hint.

#### Scenario: A new question follows correct code
- **GIVEN** the previous dictionary lookup program was accepted
- **WHEN** the student explains lookup by key and asks for help testing key presence without retrieving a value
- **THEN** the mentor addresses the distinction by asking what result the presence check should produce
- **AND** it reveals no membership operator or equivalent expression, even on different data
- **AND** the accepted submission remains intact with no further review or hint against it.

### Requirement: Preserve the boundaries on help
The mentor SHALL distinguish clarification, a new hint and a full solution. A refusal MUST leave the task, submission, stage and hint count intact and create no assistance event. An early request MUST NOT authorize later help.

#### Scenario: A question about an analogy precedes an early solution request
- **GIVEN** the student has received two hints about finding a maximum
- **WHEN** the student asks what a second price means in the previous analogy and then asks for the solution
- **THEN** the clarification and the subsequent refusal both leave the hint count at two
- **AND** the refusal offers a concrete option such as requesting another hint or trying a revised program, without giving either a hint or the solution or displaying counters.

#### Scenario: The student qualifies for help
- **GIVEN** a reviewed error, two hints and a direct request for another hint with a new explanation of the student's reasoning
- **WHEN** the mentor evaluates that reasoning and provides the third hint
- **THEN** the observation precedes the single hint event and the student receives exactly the reviewed hint or safe fallback
- **AND** a full solution remains withheld until a fresh, explicit, permitted request for that task, which produces one solution event.

#### Scenario: Unsafe feedback fails review
- **WHEN** feedback for a declined request would disclose the missing step and its single rewrite still discloses it
- **THEN** only a safe invitation to continue is shown and retained in chat history
- **AND** rejected wording and reviewer explanations are absent from student-visible responses and profile evidence.

### Requirement: Connect feedback to the unresolved learning goal
The mentor SHALL distinguish what the student has shown from what remains untested. When the student's current question concerns an unresolved part of the task, feedback SHALL focus on that part within the available level of help. An invitation to try independently MUST respect a request to stop, switch topic or receive only a verdict.

#### Scenario: The student already identified the key
- **WHEN** an eligible third hint is requested about writing a known string key inside brackets
- **THEN** the hint acknowledges the identified key and explains how the expression inside brackets determines the lookup
- **AND** the student is left to write the replacement, without another search for the key or a complete corrected line.

#### Scenario: Explaining a result leaves the original attempt unfinished
- **WHEN** the student correctly explains why their code selects the third item while the goal is to print the second
- **THEN** the mentor confirms that prediction and invites the student to try the original goal independently without supplying the replacement index
- **AND** the explanation alone does not count as a corrected program.

#### Scenario: An example tests only one of two related ideas
- **WHEN** the student who believed assignment copies a list correctly explains rebinding the second name
- **THEN** the mentor acknowledges that explanation and offers a separate prediction about mutating the shared list without supplying its outcome or declaring mastery.

### Requirement: Ground progress in the student's own words
The mentor SHALL ground a reasoning observation in a verbatim, nonempty excerpt of the current message. It MUST retain supported progress even if help is refused and MUST NOT record the mentor's own explanation as student evidence.

#### Scenario: A reply resolves a previously recorded difficulty
- **GIVEN** the profile says the student has not yet identified the types of two literals
- **WHEN** the student correctly names both types and also asks for confirmation about dictionary access
- **THEN** current progress reflects the demonstrated type distinction while retaining the historical difficulty
- **AND** the request for confirmation alone does not establish a corrected dictionary program.

#### Scenario: A quote loses formatting
- **WHEN** an assessment relies on a quote that omits backticks and no longer occurs in the message
- **THEN** no observation is committed from that quote and the mentor can still discuss the student's actual question safely.

#### Scenario: Delivery repeats after a refusal
- **WHEN** the same completed mixed request is delivered again with the same turn identifier and content
- **THEN** the student receives the identical reply with no duplicate observation, help event, new attempt or extra trace.
