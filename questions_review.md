# Phase 2 Questions Review

Review all 50 questions before running Phase 3 baselines.
A retrieved chunk counts as a **hit** if it matches any entry in `golds`: same `doc`, same subject `code` (`null` for scheme documents), and contains the exact `text` span.

## Summary

- **Total questions:** 50
- **PDFs covered:** 18 / 18
- **Questions with multi-file `golds`:** 14
- **Validation errors:** 0
- **Same-code duplicate warnings:** 0

| Type | `dev` | `test` | Total |
|---|---:|---:|---:|
| `meaning` | 10 | 15 | 25 |
| `exact` | 6 | 9 | 15 |
| `rare` | 4 | 6 | 10 |
| **Total** | **20** | **30** | **50** |

## All 50 Questions

### q01 — `meaning` / `dev`

**Question:** In Operating Systems, how are situations where processes wait indefinitely for resources categorized and handled?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `2aimlsyll.pdf` | `BCS303` | 10 | `2aimlsyll_p10_c00` | Methods for handling deadlocks; Deadlock prevention; Deadlock avoidance |
| `6aidssyll.pdf` | `BCS654B` | 28 | `6aidssyll_p28_c00` | Methods for handling deadlocks; Deadlock prevention; Deadlock avoidance |
| `6aimlsyll.pdf` | `BCS654B` | 44 | `6aimlsyll_p44_c00` | Methods for handling deadlocks; Deadlock prevention; Deadlock avoidance |
| `6csesyll.pdf` | `BCS654B` | 28 | `6csesyll_p28_c00` | Methods for handling deadlocks; Deadlock prevention; Deadlock avoidance |

### q02 — `meaning` / `dev`

**Question:** In the Algorithmic Game Theory course, what kinds of competitive play and equilibria are studied alongside multi-stage scenarios?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `2aimlsyll.pdf` | `BAI405D` | 78 | `2aimlsyll_p78_c00` | of strategic gaming and mixed strategic equilibrium |

### q03 — `meaning` / `dev`

**Question:** In Distributed Systems, which coordination topics help machines agree on event ordering, exclusive access, and choosing a leader?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `3aimlsyll.pdf` | `BCS515D` | 26 | `3aimlsyll_p26_c00` | order the events, mutual exclusion, election and consensus algorithms |

### q04 — `meaning` / `dev`

**Question:** In the Machine Learning course, which families of algorithms are students introduced to?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `6aidssyll.pdf` | `BCS602` | 5 | `6aidssyll_p05_c00` | regression, decision trees, Bayesian models, clustering, and neural networks |
| `6csesyll.pdf` | `BCS602` | 6 | `6csesyll_p06_c00` | regression, decision trees, Bayesian models, clustering, and neural networks |
| `6aimlsyll.pdf` | `BAI602` | 6 | `6aimlsyll_p06_c00` | regression, decision trees, Bayesian models, clustering, and neural networks |

### q05 — `meaning` / `dev`

**Question:** In the UI/UX lab course, which design and prototyping tool are students expected to master?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `6aidssyll.pdf` | `BADL657B` | 44 | `6aidssyll_p44_c01` | usage of Figma for designing and prototyping UI/UX |
| `6aimlsyll.pdf` | `BADL657B` | 27 | `6aimlsyll_p27_c01` | usage of Figma for designing and prototyping UI/UX |

### q06 — `meaning` / `dev`

**Question:** In Social Network Analysis, which visualization packages are recommended during practical labs to inspect groupings inside graphs?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `714aiml.pdf` | `BAD714D` | 1 | `714aiml_p01_c01` | network visualization tools (e.g., Gephi, Cytoscape) |

### q07 — `meaning` / `dev`

**Question:** In Machine Learning II, what methods combine many weak models into a stronger one?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7aimlsyll.pdf` | `BAI702` | 4 | `7aimlsyll_p04_c01` | Ensemble Learning: Boosting: Adaboost , Stumping, Bagging: Subagging, Random Forests |

### q08 — `meaning` / `dev`

**Question:** In Parallel Computing, which programming interface is taught for running programs on distributed-memory systems?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7csesyll.pdf` | `BCS702` | 5 | `7csesyll_p05_c01` | apply MPI library and parallelize the suitable programs |

### q09 — `meaning` / `dev`

**Question:** In Optical Fiber Communication, what kinds of signal loss are examined when light travels down a fiber?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7etssyll.pdf` | `BTE703` | 11 | `7etssyll_p11_c02` | Attenuation, Absorption, Scattering Losses, Bending loss |

### q10 — `meaning` / `dev`

**Question:** In the Indian Knowledge Systems syllabus, how many marks is each quiz worth toward internal assessment?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `BIKK609-Syllbus.pdf` | `BIKS609` | 2 | `BIKK609-Syllbus_p02_c00` | Each quiz is evaluated for 10 marks adding up to 20 Marks |

### q11 — `meaning` / `test`

**Question:** In Mathematics for Computer Science, which discrete and continuous probability laws are covered alongside problems on expectation and spread?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `2aimlsyll.pdf` | `BCS301` | 1 | `2aimlsyll_p01_c01` | Binomial, Poisson and normal distributions- problems |

### q12 — `meaning` / `test`

**Question:** In the Database Management System course, what is taught beyond third normal form?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `2aimlsyll.pdf` | `BCS403` | 62 | `2aimlsyll_p62_c00` | Boyce-Codd Normal Form, Multivalued Dependency and Fourth Normal Form, Join Dependencies and Fifth Normal Form |
| `714aiml.pdf` | `BCS755A` | 15 | `714aiml_p15_c00` | Boyce-Codd Normal Form, Multivalued Dependency and Fourth Normal Form, Join Dependencies and Fifth Normal Form |

### q13 — `meaning` / `test`

**Question:** In the MERN full-stack course, which server runtime and backend web framework are paired together?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `2aimlsyll.pdf` | `BDSL456C` | 87 | `2aimlsyll_p87_c00` | Node.js and Express |

### q14 — `meaning` / `test`

**Question:** In Object Oriented Programming with Java, how does the syllabus cover subclassing overrides and runtime method selection?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `2aimlsyll.pdf` | `BCS306A` | 20 | `2aimlsyll_p20_c02` | Method Overriding, Dynamic Method Dispatch |

### q15 — `meaning` / `test`

**Question:** In Project Management with Git, what temporary-saving workflow do students practice when switching between branches?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `2aimlsyll.pdf` | `BCS358C` | 45 | `2aimlsyll_p45_c00` | stash your changes, switch branches, and then apply the stashed changes |

### q16 — `meaning` / `test`

**Question:** In the Computer Networks course, which protocols handle finding routes for single destinations versus multicast groups?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `3aimlsyll.pdf` | `BCS502` | 4 | `3aimlsyll_p04_c02` | Unicast Routing protocols: RIP, OSPF, BGP, Multicasting Routing-MOSPF |

### q17 — `meaning` / `test`

**Question:** In Theory of Computation, what formal properties and standard forms are taught to analyze context-free languages?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `3aimlsyll.pdf` | `BCS503` | 9 | `3aimlsyll_p09_c00` | Normal Forms for Context-Free Grammars, The Pumping Lemma for Context-Free Languages |

### q18 — `meaning` / `test`

**Question:** In Blockchain Technology, which public network and components are introduced for building decentralized apps and smart contracts?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `6aidssyll.pdf` | `BCS613A` | 16 | `6aidssyll_p16_c00` | Ethereum Network, Wallets, Nodes, Smart contract & DApps |
| `6aimlsyll.pdf` | `BCS613A` | 17 | `6aimlsyll_p17_c00` | Ethereum Network, Wallets, Nodes, Smart contract & DApps |
| `6csesyll.pdf` | `BCS613A` | 10 | `6csesyll_p10_c00` | Ethereum Network, Wallets, Nodes, Smart contract & DApps |

### q19 — `meaning` / `test`

**Question:** In Fundamentals of Operating Systems, how does the syllabus cover fixed-size memory allocation and page tables?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `6aidssyll.pdf` | `BCS654B` | 28 | `6aidssyll_p28_c00` | Contiguous memory allocation; Paging; Structure of page table |
| `6aimlsyll.pdf` | `BCS654B` | 44 | `6aimlsyll_p44_c00` | Contiguous memory allocation; Paging; Structure of page table |
| `6csesyll.pdf` | `BCS654B` | 28 | `6csesyll_p28_c00` | Contiguous memory allocation; Paging; Structure of page table |
| `2aimlsyll.pdf` | `BCS303` | 10 | `2aimlsyll_p10_c00` | Contiguous memory allocation; Paging; Structure of page table |

### q20 — `meaning` / `test`

**Question:** In Natural Language Processing, which ready-made language databases and tools are introduced?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `6aimlsyll.pdf` | `BAI601` | 2 | `6aimlsyll_p02_c00` | WordNet, FrameNet, Stemmers, Parts-of-Speech Tagger, Research Corpora |
| `6aidssyll.pdf` | `BAD613B` | 13 | `6aidssyll_p13_c00` | WordNet, FrameNet, Stemmers, Parts-of-Speech Tagger, Research Corpora |
| `aimlsyll.pdf` | `22SAM241` | 50 | `aimlsyll_p50_c02` | World Net-Frame Net- Stemmers-POS Tagger- Research Corpora |

### q21 — `meaning` / `test`

**Question:** In the Data Engineering and MLOps syllabus, which open-source platforms are suggested for comparing automated model pipelines?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `714aiml.pdf` | `BAD714C` | 9 | `714aiml_p09_c02` | open-source MLOps tool (like MLflow, Kubeflow, or TFX) |

### q22 — `meaning` / `test`

**Question:** In Digital System Design using Verilog, where do students describe logic by how signals feed one another instead of wiring up gates?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `6etscyll.pdf` | `BEC654A` | 23 | `6etscyll_p23_c00` | Dataflow Modeling: Continuous assignments, Delay Specification, Expressions, Operators |
| `DSDV_Syllabus.pdf` | `BEC654A` | 2 | `DSDV_Syllabus_p02_c00` | Dataflow Modeling: Continuous assignments, Delay Specification, Expressions, Operators |
| `7encsyll.pdf` | `BUE755A` | 23 | `7encsyll_p23_c01` | Data flow modeling: Continuous assignments, delay specification, expressions, operators |

### q23 — `meaning` / `test`

**Question:** In the SystemVerilog course, what verification objective addresses measuring whether tests exercise design scenarios?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7encsyll.pdf` | `BUE702` | 5 | `7encsyll_p05_c01` | Understand Concepts of Functional Coverage |

### q24 — `meaning` / `test`

**Question:** In the Artificial Intelligence in Cyber Security syllabus, how is threat monitoring framed using rules versus learning from examples?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `aimlsyll.pdf` | `22SAM232` | 35 | `aimlsyll_p35_c00` | Intrusion detection with Heuristics, data-driven methods |

### q25 — `meaning` / `test`

**Question:** In Research Methodology and IPR, which Indian laws protect inventions, brands and product appearance?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `aimlsyll.pdf` | `22RMI16` | 15 | `aimlsyll_p15_c00` | Patents Act, 1970, Trade Mark Act, 1999,The Designs Act, 2000 |

### q26 — `exact` / `dev`

**Question:** What course code and title are listed for the Biology course in the IV Semester of the AI & ML scheme?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `38aimlsch.pdf` | `null` | 3 | `38aimlsch_p03_c01` | BBOK407 Biology For Engineers |

### q27 — `exact` / `dev`

**Question:** In BEC654A, which textbook sections cover the 4-to-1 Multiplexer and 4-bit Counter examples?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `6etscyll.pdf` | `BEC654A` | 23 | `6etscyll_p23_c00` | Examples-4-to-1 Multiplexer, 4-bit Counter. (Text 1: 7.1, 7.2, 7.4, 7.5, 7.6, 7.7, 7.9.1, 7.9.2) |
| `DSDV_Syllabus.pdf` | `BEC654A` | 2 | `DSDV_Syllabus_p02_c00` | Examples-4-to-1 Multiplexer, 4-bit Counter. (Text 1: 7.1, 7.2, 7.4, 7.5, 7.6, 7.7, 7.9.1, 7.9.2) |

### q28 — `exact` / `dev`

**Question:** Which book ISBN is cited for B Mahadevan's textbook in BIKS609?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `BIKK609-Syllbus.pdf` | `BIKS609` | 1 | `BIKK609-Syllbus_p01_c01` | ISBN-978-93- 91818-21-0 |

### q29 — `exact` / `dev`

**Question:** In the VII Semester AI & ML scheme, what course code is assigned to Major Project Phase-II?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `aimlsch.pdf` | `null` | 1 | `aimlsch_p01_c00`, `aimlsch_p01_c01` | BAI786 Major Project Phase-II |

### q30 — `exact` / `dev`

**Question:** In BCS755B (Introduction to Algorithms), which textbook chapters cover Kruskal’s, Dijkstra’s, and Huffman algorithms?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `714aiml.pdf` | `BCS755B` | 18 | `714aiml_p18_c00` | THE GREEDY METHOD: Kruskal’s Algorithm, Dijkstra’s Algorithm, Huffman Trees and Codes. Chapter 8 (Sections 8.1,8.2), Chapter 9 |

### q31 — `exact` / `dev`

**Question:** In BCS358A (Data Analytics with Excel), which spreadsheet summary features are listed in the course objectives?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `2aimlsyll.pdf` | `BCS358A` | 39 | `2aimlsyll_p39_c00` | Pivot Tables and Pivot Charts |

### q32 — `exact` / `test`

**Question:** Which course code corresponds to Radar Communication in the VII Semester ECE scheme?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7ecesch.pdf` | `null` | 1 | `7ecesch_p01_c01` | BEC714D RadarCommunication |

### q33 — `exact` / `test`

**Question:** In BAD703 (Data Security and Privacy), which textbook chapters and sections cover Web Security and IP Security?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7aimlsyll.pdf` | `BAD703` | 9 | `7aimlsyll_p09_c00`, `7aimlsyll_p09_c01` | Chapter 17: 17.1, 17.2     Chapter 20: 20.1, 20.2, 20.3 20.4, 20.5 |
| `DSP_BAD_Syllabus.pdf` | `BAD703` | 2 | `DSP_BAD_Syllabus_p02_c00`, `DSP_BAD_Syllabus_p02_c01` | Chapter 17: 17.1, 17.2     Chapter 20: 20.1, 20.2, 20.3 20.4, 20.5 |

### q34 — `exact` / `test`

**Question:** In BCS703 (Cryptography & Network Security), which textbook chapters cover X.509 Certificates and Public Key Infrastructures?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7csesyll.pdf` | `BCS703` | 10 | `7csesyll_p10_c00` | X.509 Certificates, Public Key Infrastructures Chapter 11: 11.1, 11.2     Chapter 14: 14.1, 14.2, 14.3, 14.4, 14.5 |

### q35 — `exact` / `test`

**Question:** In BTE714A (5G Wireless Technology), what is the ISBN of the 2021 Academic Press book by Erik Dahlman, Stefan Parkvall, and Johan Skold?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7etssyll.pdf` | `BTE714A` | 17 | `7etssyll_p17_c00` | ISBN 978-0-12-822320-8 |

### q36 — `exact` / `test`

**Question:** In BUE714B (RISC-V Processor), what topics appear in Module-2 under Representing Instructions in the Computer?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7encsyll.pdf` | `BUE714B` | 15 | `7encsyll_p15_c00` | RISC-V Fields, Logical Operations, Instructions for Making Decisions |

### q37 — `exact` / `test`

**Question:** In BIS657A, which synchronization wait commands and settings are covered in experiment 9?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `6csesyll.pdf` | `BIS657A` | 41 | `6csesyll_p41_c00`, `6csesyll_p41_c01` | Wait On, Default Settings, Static Wait, Timeout, TBox Wait and SfWaitForBusyIndicator |

### q38 — `exact` / `test`

**Question:** In the BAIL657C lab, what must be installed for experiment 8?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `6aidssyll.pdf` | `BAIL657C` | 47 | `6aidssyll_p47_c02` | Install langchain, cohere (for key), langchain-community |
| `6aimlsyll.pdf` | `BAIL657C` | 30 | `6aimlsyll_p30_c02` | Install langchain, cohere (for key), langchain-community |
| `6csesyll.pdf` | `BAIL657C` | 44 | `6csesyll_p44_c02` | Install langchain, cohere (for key), langchain-community |

### q39 — `exact` / `test`

**Question:** In 22SAM244 (Agile Technologies), what topics are listed under Module-2 Understanding XP?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `aimlsyll.pdf` | `22SAM244` | 61 | `aimlsyll_p61_c01` | The XP Lifecycle, The XP Team, XP Concepts |

### q40 — `exact` / `test`

**Question:** In BTE602 (Microwave and Antenna Theory), which textbook sections cover the Smith chart and single stub matching?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `6etscyll.pdf` | `BTE602` | 5 | `6etscyll_p05_c01` | Smith chart, Single stub matching. Text 2: 0.1, 0.2, 0.3, 3.1, 3.2, 3.3, 3.5, 3.6 |

### q41 — `rare` / `dev`

**Question:** In Social Network Analysis, which link analysis algorithms include DivRank and PathSIM?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `714aiml.pdf` | `BAD714D` | 2 | `714aiml_p02_c00` | PageRank, Personalised PageRank, DivRank, SimRank, PathSIM |

### q42 — `rare` / `dev`

**Question:** In Cloud Computing & Security, which virtualization topic mentions XOAR and a Trusted Hypervisor?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `6aimlsyll.pdf` | `BIS613D` | 14 | `6aimlsyll_p14_c00` | XOAR, A Trusted Hypervisor |
| `6csesyll.pdf` | `BCS601` | 2 | `6csesyll_p02_c00` | XOAR, A Trusted Hypervisor |

### q43 — `rare` / `dev`

**Question:** In the Embedded System Design syllabus, where is an Optocoupler listed among external interface components?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `6etscyll.pdf` | `BEC601` | 1 | `6etscyll_p01_c02` | 7- Segment LED Display, Optocoupler, Relay, Piezo buzzer |

### q44 — `rare` / `dev`

**Question:** In Data Security and Privacy, where are Mimic Functions listed for hiding data inside text?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7aimlsyll.pdf` | `BAD703` | 9 | `7aimlsyll_p09_c01` | Innocuous Text, Mimic Functions |
| `DSP_BAD_Syllabus.pdf` | `BAD703` | 2 | `DSP_BAD_Syllabus_p02_c01` | Innocuous Text, Mimic Functions |

### q45 — `rare` / `test`

**Question:** In Data Security and Privacy, where is BPCS Steganography taught for hiding information in images?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7aimlsyll.pdf` | `BAD703` | 9 | `7aimlsyll_p09_c01` | LSB encoding, BPCS Steganography, Lossless data hiding |
| `DSP_BAD_Syllabus.pdf` | `BAD703` | 2 | `DSP_BAD_Syllabus_p02_c01` | LSB encoding, BPCS Steganography, Lossless data hiding |

### q46 — `rare` / `test`

**Question:** In the Internet of Things syllabus, where is NETCONF-YANG used for system management alongside SNMP?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7csesyll.pdf` | `BCS701` | 1 | `7csesyll_p01_c01` | IOT System Management with NETCONF-YANG |

### q47 — `rare` / `test`

**Question:** In Analysis & Design of Algorithms, which section covers Strassen’s Matrix Multiplication?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `2aimlsyll.pdf` | `BCS401` | 53 | `2aimlsyll_p53_c01` | Strassen’s Matrix Multiplication |

### q48 — `rare` / `test`

**Question:** In Low Power VLSI Design, where is Clock Gating covered?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7encsyll.pdf` | `BUE714A` | 12 | `7encsyll_p12_c01` | Power Reduction in Clock Networks: Clock Gating |

### q49 — `rare` / `test`

**Question:** In Radar Communication, which module teaches Delay-Line Cancelers and Moving Target Detector under MTI radar?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7etssyll.pdf` | `BEC714D` | 25 | `7etssyll_p25_c01` | Delay-Line Cancelers, Moving Target Detector |

### q50 — `rare` / `test`

**Question:** In the Wireless and Cellular Communication syllabus, where is the Rayleigh Fading Wireless Channel covered?

| File | Code | Page(s) | Chunk ID(s) | Gold Text |
|---|---|---|---|---|
| `7etssyll.pdf` | `BTE701` | 1 | `7etssyll_p01_c01` | Rayleigh Fading Wireless Channel |
