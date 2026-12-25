# Labelling guide

What to label, how many, and why. Two different goals need two different piles:

- **Training pile**: makes the model better. Take the hard and rare cases.
- **Proof pile**: shows how good the model is. Take panels at random and never train on them.

Never move a panel from the proof pile to the training pile and keep quoting the old accuracy.

## 1. How many panels prove 99.5%

Take panels the model has never seen, count its mistakes, and read the row. "Proved" means: with 95% confidence
the true accuracy is above 99.5% (one-sided exact binomial test; `needed()` in `training/metrics.py`).

| Mistakes found | Checked panels needed |
|---:|---:|
| 0 | 598 |
| 1 | 947 |
| 2 | 1,258 |
| 3 | 1,549 |
| 5 | 2,100 |
| 10 | 3,389 |

Why 598: a model that is right 99.5% of the time gets 598 in a row right with probability 0.995^598 = 5%.

A model that is only just good enough will usually fail such a test by bad luck. For an 80% chance of passing:

| True accuracy | Checked panels needed | Mistakes allowed |
|---:|---:|---:|
| 99.9% | 1,258 | 2 |
| 99.8% | 2,366 | 6 |
| 99.75% | 3,885 | 12 |
| 99.7% | 6,279 | 22 |

**The count that matters is per claim.** "Catches 99.5% of faults" needs 598 confirmed *faulty* panels, all caught.
"99.5% per fault type" needs 598 of *each* type. At a 1 to 2% fault rate, 598 random faulty panels means looking at
30,000 to 60,000 panels, which is why always answering "normal" (98 to 99% right) proves nothing.

Smaller numbers still show something. If every one of *n* faults is caught, the true recall is at least (95% two-sided):

| Confirmed faults of one type | All caught | 95% caught |
|---:|---|---|
| 50 | above 92.9% | 86 to 99.5% |
| 100 | above 96.4% | 88.7 to 98.4% |
| 200 | above 98.2% | 91.0 to 97.6% |
| 300 | above 98.8% | 91.9 to 97.2% |
| 600 | above 99.4% | 92.9 to 96.6% |

**Panels are not independent.** Forty panels of one string on one flight, or one panel seen in five overlapping
frames, are closer to one observation than to forty. Count each physical panel once, and spread the proof pile over
at least 10 sites or flights. Results from one site prove that site only.

**Labels limit the score.** The 22 pairs of identical pictures in InfraredSolarModules carry different labels in 6
cases. No model can score 99.5% against labels that disagree more often than 0.5%. So every proof-pile panel is
labelled by two people who do not see each other's answer or the model's; a third settles differences. Report how
often the two agreed next to every accuracy figure.

## 2. First: label public images that have no labels yet

No own photos are needed to start. Order of value:

| Source | Licence | What to label | Why |
|---|---|---|---|
| Vietnamese UAV set, thermal frames outside the 3,000 labelled ones (6,839 frames, Zenodo 23942610, matrices in degrees C) | CC BY 4.0 | Random frames of plants BIM2 and TNDL, every panel | Those plants have 105 and 50 labelled frames. Their labelled frames were picked because they contain a fault, so a fair fault rate is missing |
| Same set, its 156 frames reviewed as fault-free | CC BY 4.0 | Panel outlines only | Clean false-alarm test |
| Same set, RGB photos (parts 2 to 5, about 1 to 1.5 cm per pixel) | CC BY 4.0 | Soiling, droppings, vegetation, broken glass | The only open aerial RGB photos found with matching thermal. Too coarse for snail trails and hairline cracks |
| PVIS-10K, 22 rooftop plants (Zenodo 23886365) | CC BY 4.0 | The same RGB faults; panel outlines exist | Many sites, whole-site splits given |
| Thermal photos of a 50 MW plant in India (Hugging Face, Manishsahu53) | Apache 2.0 as stated by the uploader | Every panel in random frames | Another country and plant |

Targets for this round, per fault type:

| Step | Confirmed examples per type | From at least | What it buys |
|---|---:|---:|---|
| Start a type at all | 100 | 3 sites | a first detector, recall known to about ±10 points |
| Useful | 300 to 500 | 5 sites | recall known to about ±3 points |
| Dependable at new sites | 1,000 to 2,000 | 10 sites | most of the gain available from more data |
| Proof, separate pile | 600 or more | 10 sites | a 99.5% recall claim, if nothing is missed |

Plus about 10 normal panels for each faulty one, from the same frames. These training sizes are planning figures, not
guarantees: after each round, train on a quarter, half and all of the labels, and stop adding a type when the last
doubling no longer helps.

Labels made from pictures alone say what a person saw. They do not confirm the electrical cause.

## 3. Which photos

| Fault | Photo needed | Confirm with |
|---|---|---|
| Hot cell, several hot cells | radiometric thermal, 3 cm per pixel or finer | temperature step to neighbours; 10 K or more is what IEC TS 62446-3 lists as a heated cell |
| Hot spot smaller than a cell | thermal, 1.5 cm or finer | close-up |
| Bypass diode, substring | thermal, 8 cm or finer | I-V curve, or diode test |
| Module or string offline | thermal, 15 cm or finer, whole table in view | inverter or string current |
| Shading, vegetation | thermal and RGB of the same moment | RGB |
| Snail trail | RGB, about 1.2 mm per pixel | close-up |
| Visible crack, broken glass | RGB, 2 mm or finer | close-up |
| Soiling, droppings | RGB, 3 to 5 mm | close-up |
| Discolouration | RGB, 3 to 5 mm, even light | close-up |

Thermal flights: irradiance above 600 W/m², clear sky, camera close to straight down, no sun glint, radiometric files
kept in their original form. Also collect what fools the model: glint, junction-box warmth, table ends, birds, wet
panels, low sun, other panel types (half-cut, thin film, glass-glass).

Fine cell cracks cannot be labelled from drone thermal or RGB photos. They need electroluminescence imaging.

## 4. Label file

`labels.csv`, UTF-8, one row per finding. A panel without a fault gets one row with `normal`.

```csv
source,site_id,flight_id,image,panel_id,x1,y1,x2,y2,x3,y3,x4,y4,modality,fault_type,certainty,labeller,confirmed_by,split,note
vn-uav,TNDL,TNDL_20260411_30M_T1,DJI_x_T.JPG,,299.7,202.8,375.2,204.2,374.5,239.4,299.1,238.1,thermal,hot_cells_multiple,sure,A,,train,
own,S01,S01_F2,thermal.tif,T3-R1-C7,,,,,,,,,thermal,bypass_diode,sure,B,iv_curve,proof,
own,S01,S01_F2,thermal.tif,T3-R1-C8,,,,,,,,,thermal,normal,sure,B,,proof,
```

| Column | Meaning |
|---|---|
| `source`, `site_id`, `flight_id` | where it comes from. `site_id` decides the split, so it must be right. Use codes, not customer names |
| `image`, `panel_id` | the picture, and the id from `panels.geojson` when there is one |
| `x1` to `y4` | panel corners in image pixels, only needed without a `panel_id` |
| `modality` | `thermal` or `rgb` |
| `fault_type` | `normal`, `hot_cell`, `hot_cells_multiple`, `hot_spot`, `hot_spots_multiple`, `bypass_diode`, `bypass_diode_multiple`, `module_offline`, `string_offline`, `shading`, `vegetation`, `soiling`, `possible_broken_module`, `snail_trail`, `visible_crack_or_broken_glass`, `bird_dropping`, `discolouration`, `other` |
| `certainty` | `sure` or `unsure`. Unsure rows are not used for training or proof |
| `labeller` | a code for the person. Two rows from two people for every proof-pile panel |
| `confirmed_by` | empty, `close_up`, `iv_curve`, `current`, `electroluminescence` |
| `split` | `train`, `val` or `proof`, the same for a whole site |

Labels and pictures of customers stay out of this repository; it is public.

## 5. Later, optional: own sites

Best single step at any new site: run the tool, then check 300 random panels it called `normal` and everything it
flagged. No missed fault in the 300 means the miss rate among "normal" panels is below 1% (95% confidence); 598 are
needed to show below 0.5%. Add what was wrong to the training pile, and fly the next site for proof.
