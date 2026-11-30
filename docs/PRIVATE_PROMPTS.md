# External Prompt Interface

Experimental VLM prompt templates (system instructions, monitoring templates, tool-selection prompts, and replanning prompts) are not committed to this repository, and there are no built-in fallback templates. Public response schemas, action routing logic, task annotation templates, and evaluation protocols are included in full.

## Loading Prompts at Runtime

`emboeagle/private_prompts.py` loads prompt templates from an external JSON file specified by `EMBOEAGLE_PROMPTS_FILE`:

- The file **must reside outside the repository root**; paths inside the repository are rejected.
- Importing the package and preparing evaluation manifests do not require `EMBOEAGLE_PROMPTS_FILE`.
- Live evaluation validates the prompt bundle upfront before loading models and raises `PrivatePromptError` if any required template is missing or malformed.

## Bundle Schema

The expected JSON structure is defined in [`schemas/prompt_bundle.schema.json`](../schemas/prompt_bundle.schema.json), and the complete list of required keys, template types, and runtime slot counts is listed in [`schemas/prompt_requirements.json`](../schemas/prompt_requirements.json):

- `version` must be `1`, and `prompts` maps each required template key to its template definition.
- Plain text templates are JSON strings.
- Segmented templates are JSON arrays mixing literal strings and 0-based integer slot indices.
- Callers format slot values beforehand; the loader only concatenates segments and never evaluates code (`eval`) or template expressions.
- Module-level templates are loaded lazily and resolved into plain strings before being passed to the file bridge, callbacks, or chat APIs.
- Bundles are cached per process; restart the worker after editing the file.

You can author your own prompt bundle conforming to these schemas to run the full pipeline. Keep in mind that changing prompt wording alters VLM behavior relative to the paper's experiments. Unit tests use temporary synthetic strings to exercise the interface and control flow.

## Local Run Hygiene

Runtime VLM requests, responses, and logs contain rendered prompts and should stay inside local run directories (`runs/`, `logs/`, `results/`), which are excluded by `.gitignore`.
