# The study as an ontology

The study's reports say what was found. This folder says what the words mean and how the things behind them are linked: where a drive sits,
what it is, why it fails, what warns of it, and what is done. A program can then ask questions that join meaning and numbers, such as
which failure causes have no warning sign.

It is small on purpose: 22 classes, about 1,000 lines of facts, no daily rows. It uses public Backblaze data only.

| File | What it holds |
|---|---|
| [`ontology.ttl`](ontology.ttl) | The classes and links, in RDF, RDFS and a little OWL (inverse links, disjoint classes) |
| [`fmea.ttl`](fmea.ttl) | The FMEA's nine rows as links: cause, warning sign, action |
| [`shapes.ttl`](shapes.ttl) | Rules the data must follow (SHACL) |
| [`queries/`](queries) | Eight questions in SPARQL |
| `build/` | The facts, made from `reports/tables` by [`scripts/ontology.py`](../scripts/ontology.py). Not in git |

## Run it

It needs Java 21 and [Apache Jena Fuseki 6](https://jena.apache.org/download/) (free, Apache 2.0, about 51 MB). It doesn't need the raw data.

```bash
export FUSEKI_HOME=<where you unpacked Fuseki>
python scripts/ontology.py          # build the facts, check the rules, run every query, draw the figures
python scripts/ontology.py serve    # keep it running for your own queries, at http://127.0.0.1:3031/drives/sparql
```

The server answers on your own computer only and accepts no changes. [`tests/test_ontology.py`](../tests/test_ontology.py) checks every
answer against the study's tables, and plants five faults to see that the rules catch each one.

## What it found

- **A mistake in the study.** The location study said that in 11 of the 12 worst slots, two to five drive models failed in turn. It had
  counted every model that sat in the slot, including drives that hadn't failed. Query 6 counts only the ones that failed: it is 9 of the 12,
  and two to four models. The study is corrected.
- **A quirk in the data.** One rule says a new drive doesn't arrive before the old one leaves. One drive broke it: it was logged for a
  single day in a slot where another drive was still running. It is kept as a stay, and not counted as a replacement.

## Aligned with ISA-95

Location and assets use the ISA-95 (IEC 62264) idea of keeping a *place with a role* apart from the *thing that fills it*. A slot is a place.
A drive is a thing. A stay links them for a time, which ISA-95 calls an equipment asset mapping. This is alignment, not compliance: the
standard costs money and wasn't consulted. The matches were checked against two free sources, the OPC Foundation's
[ISA-95 model](https://reference.opcfoundation.org/specs/OPC-10030/7.4.1) and MESA International's
[B2MML schemas](https://github.com/MESAInternational/B2MML-BatchML). B2MML is used courtesy of MESA International.

## The questions

### 1. Which concepts are there, and how are they linked?

![1. Which concepts are there, and how are they linked?](../reports/figures/83_ontology_concepts.png)

The equipment on the left, the drives in the middle, and the failure causes on the right.

```sparql
# Which concepts are there, and how are they linked?
SELECT ?from ?link ?to WHERE {
  { ?p a owl:ObjectProperty ; rdfs:label ?link ; rdfs:domain/rdfs:label ?from ; rdfs:range/rdfs:label ?to .
    FILTER NOT EXISTS { ?other owl:inverseOf ?p } }
  UNION
  { ?c a owl:Class ; rdfs:label ?from ; rdfs:subClassOf/rdfs:label ?to . BIND("is a kind of" AS ?link) }
} ORDER BY ?link ?from ?to
```

### 2. What warns of each failure cause, and what is done?

![2. What warns of each failure cause, and what is done?](../reports/figures/84_ontology_causes.png)

Only one cause has no warning sign: sudden failure, 27% of failures. The 6% of them that raised an alarm did so on a reading only Seagate reports (query 7). Early-life defects and the weak model do have the sign, but it seldom comes in time. The group rows use measured rebuild times and unreadable sectors, as in the README's rescoring.

```sparql
# What warns of each failure cause, what is done about it, and which causes have no warning sign?
SELECT ?row ?group ?cause ?effect ?sign ?action ?caught ?why WHERE {
  ?chain a :FailureChain ; rdfs:label ?row ; :hasCause/rdfs:label ?cause ; :hasEffect/rdfs:label ?effect ; :shareCaughtInTime ?caught .
  OPTIONAL { ?chain rdfs:comment ?group }
  OPTIONAL { ?chain :detectedBy ?s . ?s rdfs:label ?sign ; :answeredBy/rdfs:label ?action }
  OPTIONAL { ?chain :noWarningBecause ?why }
} ORDER BY ?row
```

### 3. Where does a drive sit, and what does ISA-95 call each level?

![3. Where does a drive sit, and what does ISA-95 call each level?](../reports/figures/85_ontology_levels.png)

Two matches are clear and three are judgment calls. Nothing in ISA-95 fits a slot.

```sparql
# Where does a drive sit, and what does ISA-95 call each level? The example is the slot with the most failures.
SELECT ?order ?level ?isa95 ?example ?note WHERE {
  { SELECT ?slot WHERE { ?stay :inSlot ?slot ; :endedInFailure true } GROUP BY ?slot ORDER BY DESC(COUNT(*)) ?slot LIMIT 1 }
  ?slot :isPartOf* ?place .
  ?place a ?class ; rdfs:label ?example .
  ?class rdfs:label ?level ; :isa95Term ?isa95 ; :levelOrder ?order ; :matchNote ?note .
} ORDER BY ?order
```

### 4. Which models fail most, and did they warn?

![4. Which models fail most, and did they warn?](../reports/figures/86_ontology_models.png)

The 24 models with enough failures to judge. ST24000NM002H is the one to worry about: second-highest failure rate, and an alarm before only 20% of its failures.

```sparql
# Which models fail most, and how many of their failures raised an alarm first?
SELECT ?model ?maker ?drives ?failures ?afr ?low ?high ?alarmed ?pattern WHERE {
  ?m a :DriveModel ; rdfs:label ?model ; :madeBy/rdfs:label ?maker ; :drives ?drives ; :failures ?failures ;
     :afr ?afr ; :afrLow ?low ; :afrHigh ?high ; :shareAlarmed ?alarmed .
  OPTIONAL { ?m :agePattern ?pattern }
} ORDER BY DESC(?afr)
```

### 5. What happened in the slot with the most failures?

![5. What happened in the slot with the most failures?](../reports/figures/87_ontology_slot_history.png)

Seven drives of three models failed there in 27 months. The eighth has run for 348 days.

```sparql
# What happened, drive by drive, in the slot with the most failures?
SELECT ?place ?drive ?model ?maker ?from ?to ?startKnown ?failed ?gapBefore WHERE {
  { SELECT ?slot WHERE { ?s :inSlot ?slot ; :endedInFailure true } GROUP BY ?slot ORDER BY DESC(COUNT(*)) ?slot LIMIT 1 }
  ?slot rdfs:label ?place .
  ?stay :inSlot ?slot ; :firstSeenOn ?from ; :lastSeenOn ?to ; :startKnown ?startKnown ; :endedInFailure ?failed ; :ofDrive ?d .
  ?d rdfs:label ?drive ; :isOfModel ?m .
  ?m rdfs:label ?model ; :madeBy/rdfs:label ?maker .
  OPTIONAL { ?r :drivesIn ?stay ; :gapDays ?gapBefore }
} ORDER BY ?from ?to
```

### 6. In the worst slots, did different models fail?

In 9 of 12, yes, which points to the slot and not the drive model. In the other three only one model failed, so this can't tell.

```sparql
# In which slots did four or more drives fail, and were they of different models? Then the drive model isn't the cause.
SELECT ?place (COUNT(DISTINCT ?stay) AS ?failures) (COUNT(DISTINCT ?m) AS ?models) WHERE {
  ?stay :inSlot ?slot ; :endedInFailure true ; :ofDrive/:isOfModel ?m .
  ?slot rdfs:label ?place .
} GROUP BY ?place HAVING (COUNT(DISTINCT ?stay) >= 4) ORDER BY DESC(?failures) ?place
```

### 7. Which readings behind the warning sign are missing?

HGST, Toshiba and WDC drives don't report uncorrectable errors (SMART 187), and 4% of Toshiba's don't report pending sectors.

```sparql
# Which readings behind a warning sign do a maker's drives not report?
SELECT ?sign ?reading ?number ?maker ?share WHERE {
  ?w a :WarningSign ; rdfs:label ?sign ; :readFrom ?r .
  ?r rdfs:label ?reading ; :smartNumber ?number .
  ?c :coverageOf ?r ; :coverageBy/rdfs:label ?maker ; :shareOfDrives ?share .
  FILTER(?share < 0.99)
} ORDER BY ?number ?maker
```

### 8. Which models wear out with age, unseen?

Three: ST24000NM002H, HUH728080ALE600 and MG08ACA16TEY. For these, watching the readings alone misses most failures.

```sparql
# Which models wear out with age and still give an alarm before fewer than half of their failures?
SELECT ?model ?failures ?afr ?alarmed WHERE {
  ?m a :DriveModel ; rdfs:label ?model ; :agePattern "wear-out" ; :failures ?failures ; :afr ?afr ; :shareAlarmed ?alarmed .
  FILTER(?alarmed < 0.5)
} ORDER BY ?alarmed
```

## What it doesn't do

- Locations are known only from July 2023, and only the 42 slots with three or more failures are loaded.
- Replacements are inferred from one drive following another. The data has no work orders.
- The failure causes come from the study's FMEA, so they are as good as that judgment.
