# 942. 增减字符串匹配

[力扣中国站原题](https://leetcode.cn/problems/di-string-match/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

构造零到 n 的一个排列，使相邻数字满足指定升降关系。

## 按升降方向取剩余最小值或最大值

每次需要上升就输出未使用的最小值，需要下降就输出最大值，同时收缩可选区间。

## 为什么成立

选择最小值后所有剩余数都比它大，选择最大值后所有剩余数都比它小，后续任何合法选择都会满足已处理的符号。

## Python 3 实现

```python
class Solution:
    def diStringMatch(self, s):
        lo, hi = 0, len(s)
        answer = []
        for c in s:
            if c == "I":
                answer.append(lo)
                lo += 1
            else:
                answer.append(hi)
                hi -= 1
        answer.append(lo)
        return answer
```

时间为 O(n)，辅助空间为 O(1)，不含输出。

## 边界与验证

n 个关系决定 n+1 个位置，最后一个数字必须补上。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
