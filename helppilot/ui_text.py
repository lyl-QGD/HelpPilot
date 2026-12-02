"""Chinese labels for persisted demo values; storage identifiers stay unchanged."""
_LABELS = {
    "Alice Nguyen": "爱丽丝·阮", "Bob Martinez": "鲍勃·马丁内斯",
    "Carla Singh": "卡拉·辛格", "David Okoye": "大卫·奥科耶", "Emma Larsson": "艾玛·拉尔森",
    "Wireless Headphones": "无线头戴式耳机", "Mechanical Keyboard": "机械键盘",
    "USB-C Cable (2-pack)": "USB-C 数据线（两条装）", "Noise-Cancelling Earbuds": "降噪入耳式耳机",
    "Standing Desk": "升降桌",
    "lost": "包裹丢失", "in_transit": "运输中", "delivered": "已送达", "processing": "备货中",
    "answer_directly": "普通咨询", "use_tools": "查询订单或调用工具", "escalate_to_human": "转人工处理",
    "get_order": "查询订单", "get_tracking": "查询物流", "check_refund_policy": "检索知识库",
    "create_refund_draft": "创建退款草案", "log_to_crm": "记录客户备注",
    "create_ticket": "创建转人工工单", "issue_refund": "执行退款", "send_reply": "发送回复",
}


def display_text(value: str) -> str:
    return _LABELS.get(value, value)
