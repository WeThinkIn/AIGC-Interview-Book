# 1673. 找出最具竞争力的子序列

[力扣中国站原题](https://leetcode.cn/problems/find-the-most-competitive-subsequence/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

按原有顺序选取 k 项，使结果字典序最小。

## 在可删预算内弹出较大的前缀尾项

维护最多 k 个候选。新数比栈顶小时，在剩余删除次数内尽量弹出较大旧值，随后加入新数。栈已满且无法改善时丢弃新数。

## 为什么成立

用更小的新数替换最靠前的可删大数会使字典序严格下降。删除预算确保仍能凑满 k 个元素。栈已满时，未处理元素个数正好就是剩余可删次数。

## Python 3 实现

```python
class Solution:
    def mostCompetitive(self, nums, k):
        remove = len(nums) - k
        stack = []
        for x in nums:
            while remove and stack and stack[-1] > x:
                stack.pop()
                remove -= 1
            if len(stack) < k:
                stack.append(x)
            else:
                remove -= 1
        return stack
```

时间为 O(n)，辅助空间为 O(k)，含结果。

## 边界与验证

相等时保留较早出现的值，给后续选择留下更多空间。k 等于数组长度时不得弹出。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 数组 · 单调栈

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
