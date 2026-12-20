# 1773. 统计匹配检索规则的物品数量

[力扣中国站原题](https://leetcode.cn/problems/count-items-matching-a-rule/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

统计指定属性等于给定值的物品数量。

## 先定位规则列再逐行比较

把类型、颜色和名称映射到固定列号，只读取规则指定的一列并累计相等次数。

## 为什么成立

每件物品满足条件当且仅当这一列与给定值完全相等，因此每行贡献恰好为零或一。

## Python 3 实现

```python
class Solution:
    def countMatches(self, items, ruleKey, ruleValue):
        col = {"type": 0, "color": 1, "name": 2}[ruleKey]
        return sum(row[col] == ruleValue for row in items)
```

时间为 O(nL)，L 为属性最大长度，辅助空间为 O(1)。

## 边界与验证

其他属性即使碰巧与目标值相等，也不计入本次匹配。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
