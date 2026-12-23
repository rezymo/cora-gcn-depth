# Figure gallery

[Study overview](../../) · [Results and limitations](../) · [Data behind the plots](../tables/)

Open a figure at full resolution by selecting it. The original experiment produced 16 figures. The depth overview, seed plot and grouped error chart are derived from the archived tables.

## Depth and stability

### How depth changes classification

The blue training curve stays high after validation has started to fall. Bands show one sample standard deviation across seeds.

[![How depth changes classification](depth_profile.png)](depth_profile.png)

### Variation between runs

Horizontal offsets separate five runs at each integer depth. The seven-layer range is 45.5 percentage points.

[![Variation between runs](seed_spread.png)](seed_spread.png)

### Selecting depth

The highest mean validation score occurs at two layers. The training curve alone would favour a different depth.

[![Selecting depth](layers_effect.png)](layers_effect.png)

### Checking generalisation

Validation and test trajectories broadly agree. Only validation is used to select depth.

[![Checking generalisation](validation_vs_test.png)](validation_vs_test.png)

### Inside a single fit

Follow loss and F1 separately for seed 0. Dashed lines mark selected epochs. Horizontal scales differ by model.

[![Inside a single fit](training_curves.png)](training_curves.png)

## Graph and receptive fields

### Label balance and degree

Each topic contributes 20 training labels. The test set is uneven and some papers have many more links than others.

[![Label balance and degree](eda_balance_and_degree.png)](eda_balance_and_degree.png)

### The citation network

Colours encode topic. A layout position has no direct interpretation as a feature or a measured similarity.

[![The citation network](cora_graph.png)](cora_graph.png)

### Where labels are available

The three masks cover 1,640 papers. The remaining 1,068 participate in message passing.

[![Where labels are available](graph_by_split.png)](graph_by_split.png)

### Seven views of the graph

Compare the spread of each topic on the same layout. Cross-topic edges can mix dissimilar signals.

[![Seven views of the graph](graph_by_topic.png)](graph_by_topic.png)

### Mean graph reach

Ten hops cover 81.6% of nodes on average. A reachable node may still have very little influence.

[![Mean graph reach](receptive_field.png)](receptive_field.png)

### A single starting paper

The example is selected for typical two-hop reach. Its five- and ten-hop neighbourhoods need not be typical.

[![A single starting paper](receptive_field_example.png)](receptive_field_example.png)

## Representation diagnostics

### Propagation without fitting

Repeated normalised aggregation reduces mean cosine distance between feature vectors. There are no learned weights in this comparison.

[![Propagation without fitting](smoothing_alone.png)](smoothing_alone.png)

### After training

Mean distance initially rises with depth. A one-layer classifier has no hidden layer, so its value is undefined.

[![After training](hidden_layer_mad.png)](hidden_layer_mad.png)

### Distances within each mask

Distances use distinct non-zero representations within each group. The masks have different sizes and class compositions.

[![Distances within each mask](hidden_layer_mad_by_split.png)](hidden_layer_mad_by_split.png)

### A joint intervention

At ten layers, removing both regularisers changes the distance and the training fit. The design cannot separate their individual contributions.

[![A joint intervention](hidden_layer_mad_with_and_without_regularisation.png)](hidden_layer_mad_with_and_without_regularisation.png)

### A qualitative view of the embeddings

Inspect local colour mixing within each panel. Separate projections do not share coordinate systems. Apparent cluster distances can be misleading.

[![A qualitative view of the embeddings](tsne_embeddings.png)](tsne_embeddings.png)

## Where predictions fail

### Errors by local agreement

The two-layer model makes proportionally more mistakes in the smaller group. Group sizes are 882 and 118, and the breakdown uses seed 0.

[![Errors by local agreement](neighbour_errors.png)](neighbour_errors.png)

### Which topics get confused?

Read each row as a true class. Its diagonal gives recall. Rounding can move the displayed row sum slightly away from one.

[![Which topics get confused?](confusion_matrices.png)](confusion_matrices.png)

### Errors in context

Red marks misclassified test nodes for seed 0. Dense regions contain more nodes, so use group rates before inferring unequal risk.

[![Errors in context](errors_on_graph.png)](errors_on_graph.png)
