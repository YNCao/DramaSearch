# Graph Construction and Clue-Based QA Generation Pipeline

## Overview

This repository contains a modular pipeline for processing caption data to construct structured graphs, extract entity relationships, and generate clue-based guess-the-answer questions. The workflow sequentially transforms unstructured caption text into structured knowledge graphs and leverages these graphs to produce controllable clue sets and corresponding QA pairs.

## Pipeline Workflow

The pipeline consists of 10 sequential steps, each with dedicated scripts, inputs, and outputs. Execute the scripts in the order listed below for end-to-end processing.

### Step 1: Event Extraction and Information Structuring from Captions

- **Script**: `gen_events.py`
- **Functionality**: Splits input captions into discrete events and performs structured processing on each event. Extracts core entities (e.g., locations, characters, objects) and their attributes from events.
- **Output**: Structured event data (dictionary format) containing events and their associated entity sets (locations, characters, etc.).

### Step 2: Entity Co-occurrence Relation Extraction

- **Script**: `gen_entity-entity_relation.py`
- **Functionality**: Extracts all unique entities from the structured event data (output of Step 1) and identifies co-occurrence relationships between entities.
- **Output**: `entity_cooccurrences.json` (stores entity pairs and their co-occurrence metadata).

### Step 3: Flatten Event Hierarchy

- **Script**: `gen_flatten_event.py`
- **Functionality**: Removes the hierarchical association between original captions and events (preserved in Step 1's output). Flattens all events into a single-level collection for subsequent graph construction.
- **Output**: `flattened_events.json` (list of flattened events with structured entity information).

### Step 4: Entity-Event Graph Construction

- **Script**: `gen_event-entity_graph.py`
- **Functionality**: Constructs a knowledge graph modeling the relationships between entities and the events they participate in.
- **Output**: `entity_event_graph.json` (graph data structure with entities and events as nodes, and participation as edges).

### Step 5: Dual Graph Construction (Entity-Event & Entity-Location)

- **Script**: `gen_event-time-loc_graph.py`
- **Functionality**: Builds two specialized knowledge graphs:
  - Entity-Event Relationship Graph: Maps entities to the events they are involved in.
  - Entity-Location Relationship Graph: Maps entities to their associated locations.
- **Outputs**:
  - `event_time_bidirectional.json` (bidirectional entity-event relationship graph)
  - `event_location_bidirectional.json` (bidirectional entity-location relationship graph)

### Step 6: Event-Event Type Mapping Graph

- **Script**: `gen_event_label_mapping.py`
- **Functionality**: Constructs a graph linking individual events to their corresponding event types (e.g., "meeting", "travel", "conversation").
- **Output**: `event_label_bidirectional.json` (bidirectional event-event type mapping graph).

### Step 7: Character List Extraction

- **Script**: `extract_characters.py`
- **Functionality**: Extracts all unique character entities from the processed data. This step can be replaced with a pre-provided character list or character relationship table if available.
- **Outputs**:
  - `all_characters.txt` (plain text list of all extracted characters)
  - `all_characters.json` (JSON-formatted list of all extracted characters)

### Step 8: Minimal Clue Set Generation (Multi-Event Source)

- **Script**: `get_target_clues_step1_multi-events.py`
- **Functionality**: Generates minimal clue sets for QA generation, with configurable control over the number of source events (i.e., clues are derived from N events).
- **Output**: `results_closed_{num_events}-events_0-clues_{set_count}.json`(Where `num_events` = number of source events, `set_count` = number of generated clue sets (theoretically equal to the maximum number of QA pairs possible)).

### Step 9: Controllable Additional Clue Set Generation

- **Script**: `get_target_clues_step2_multi-events.py`
- **Functionality**: Generates clue sets with controllable numbers of additional clues (default: 1; additional clues may require debugging for higher counts). This step can be executed iteratively to produce clue sets with decreasing difficulty (more clues = lower difficulty).
- **Output**: `results_closed_{num_events}-events_{num_clues}-clues_{set_count}.json`(Where `num_clues` = total number of clues per set, `num_events` = source event count, `set_count` = number of clue sets).

### Step 10: Clue-Based Riddle-Style QA Generation

- **Script**: `mhqa-guess.py`
- **Functionality**: Converts clue sets (output of Step 8/9) into prompts and invokes a large language model (LLM) API to generate guess-the-answer style questions.
- **Output**: `results_closed_{num_events}-events_{num_clues}-clues_{set_count}_mhqa_{api_model}.json`(Where `api_model` = name of the LLM API used (e.g., "gpt-4", "llama-3")).



## Multi-hop Question and Riddle-style Multi-hop Question Generation Workflow

The above sections detail the complete production steps for **riddle-style questions** (Type 1 and Type 2 QA). For **multi-hop questions** (Type 3 QA) and **riddle-style multi-hop questions**  (Type 4 QA), the following dedicated scripts and workflows are provided:

### 1. Standard Multi-hop Question Generation

- **Clue Sampling Script**: `get_target_clues_one_event_multi-hop_clues.py`
- **Functionality**: Samples clues specifically for multi-hop question generation.
- **Question Generation Script**: `mhqa-multi-hop.py`
- **Functionality**: Invokes the API to batch generate multi-hop questions based on the sampled clues.

### 2. Riddle-style Multi-hop Question Generation

- **Clue Generation Scripts**: `get_target_clues_multi-events_multi-hop_clue_extension.py` and `merge_multi-hop_clues.py`
- **Functionality**: `get_target_clues_multi-events_multi-hop_clue_extension.py` extracts multi-hop clues from multiple events, and `merge_multi-hop_clues.py` processes and merges the extracted clues and 1-hop question to generate valid clue data.
- **Question Generation Script**: `mhqa-guess-hop.py`
- **Functionality**: Invokes the API to batch generate riddle-style multi-hop questions based on the merged clue data.

## Output File Naming Convention

All output files follow a consistent naming scheme to enable traceability:

- `{num_events}`: Number of source events for clue generation.
- `{num_clues}`: Total number of clues per set (0 = minimal clues, ≥1 = minimal + additional clues).
- `{set_count}`: Number of generated clue sets (corresponds to potential QA pairs).
- `{api_model}`: Name of the LLM API used for question generation.

This pipeline provides a flexible framework for converting unstructured caption data into structured knowledge graphs and generating controllable, difficulty-scalable riddle-style questions. 

