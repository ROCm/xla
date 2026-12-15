---
name: ef-cluster-report
description: Use this when a user requests the status of the EngFlow cluster
---

# EngFlow Cluster Report

Using `kubectl`, query the status of the do-atl1-engflow-cluster Kubernetes cluster. This is a DOKS cluster living in DigitalOcean, and the main application it hosts is EngFlow in the actinolite namespace. Use the kubeconfig found in `/data/engflow-cluster-kubeconfig.yaml` to connect to the cluster. There's also an instance of Prometheus in the monitoring namespace that can be used for collecting metrics. You can also use VictoriaMetrics in the actinolite namespace to collect EngFlow queue information, but you'll have to port-forward to it to read anything.

The output should be devided into these sections:
 - Summary - The general health of the cluster and the EngFlow service. Mention any major problems that need to be addressed immediately.
 - Queue - The current size and 24-hour peaks of the EngFlow actions queue for each EngFlow pool.
 - Nodes - A statement on the health of each node in the engflow-gpu pool. Include a columns for average, 24-hour, and weekly peak disk, memory, compute, and GPU memory and compute usage over the past 24 hours as well as a column indicating whether the node is available to EngFlow workers for exectution and a column to capture anything notable about this node (i.e. special taints that the others don't have, odd errors, etc).
 - Services - Check that the EngFlow and Prometheus services are all available.
 - Outages - Only include this section if there's a major problem with the cluster that is impacting Engflow or worker availability. Explicitly check for,
  * Processes on nodes that are stuck in the D-state
  * Pods stuck in "Terminating"

Feel free, but not required, to add sections as you see fit.

Do not add, delete, or modify anything in the cluster.
