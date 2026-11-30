"""Serialize actual Ultralytics metrics, keeping AP and operating-point P/R distinct."""


def detection_metrics(metrics):
    p, r = float(metrics.box.mp), float(metrics.box.mr)
    per_class = {}
    for index, cls in enumerate(metrics.box.ap_class_index):
        cp, cr, ap50, ap = tuple(float(v) for v in metrics.box.class_result(index))
        per_class[str(int(cls))] = dict(
            class_name=metrics.names[int(cls)], precision=cp, recall=cr, map50=ap50, map50_95=ap
        )
    return dict(
        precision=p,
        recall=r,
        f1=2 * p * r / (p + r) if p + r else 0,
        map50=float(metrics.box.map50),
        map50_95=float(metrics.box.map),
        per_class=per_class,
        metric_note="P/R at evaluated split's smoothed mean-F1 point; AP is a confidence sweep; fixed operating thresholds evaluated separately",
    )
