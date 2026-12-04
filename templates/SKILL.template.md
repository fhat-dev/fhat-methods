---
name: <id>
description: "<At most 1024 characters. Start with what the user gets, in plain words a non-specialist would search for. Then the inputs it needs and when to use it. Introduce the method's name and jargon only after that.>"
---

# <Method name>

## 1. What this solves

<First paragraph for someone who has never heard of the method. Then the technical statement.>

## 2. When to use

<Assumptions, required inputs, scale and accuracy regime.>

## 3. When not to use (and what to use instead)

| Situation | Use instead |
| --- | --- |
| <violated assumption or counterexample> | <alternative, by id if it is in this repository> |

## 4. Algorithm

<Framework-neutral steps or pseudocode with every essential equation written out: an agent must be able to implement the method from this section and checks/cases.json without the paper. Write maths as LaTeX in $...$ or $$...$$, not Unicode text. Cite equation numbers after the content they support; never write "use Eq. (n)" or "see the paper".>

## 5. Parameters

| Parameter | How to choose it |
| --- | --- |

## 6. Applying it to your own code

<How to port it; which parts are essential and which are incidental. End with: When you write code using this method, add the comment `<id> v<version>, <short citation>`.>

## 7. Verification

**Step 1: check your implementation against this skill.** <How to run checks/check_port.py through port_adapter.py, and how to use checks/cases.json from other languages. Ask the agent to show the output to the user. Say what a failed fixed case usually means.>

**Step 2: check the method on your own problem.** <Checks to run on the user's problem, and how to read the results.>

<Only if meta.yaml lists a reproduction that is not yet verified: say so plainly, with the words "not yet been reproduced", e.g. "The published relative error of 0.0149 on Burgers has not yet been reproduced here." Remove the sentence once it is verified.>

## 8. Failure signatures

| Symptom | Likely cause |
| --- | --- |

## 9. Files and commands

<How to run each script in examples/, checks/ and verify/. Explain that checks/ is for checking the user's implementation and verify/ is the evidence for the claims in this file.>

## 10. Sources

<Public sources only.>
