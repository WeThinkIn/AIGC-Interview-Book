# 525. 连续数组

[力扣中国站原题](https://leetcode.cn/problems/contiguous-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/contiguous-array/submissions/764053772/)已核对 566/566 个用例。运行时间 60 ms，击败 **99.65%**，内存 25 MB，击败 59.08%。 [查看同语言对比](../../官方判题.md)

求二进制数组中零与一数量相等的最长连续段。

## 记录每种零一差值的最早位置

遇到一加一，遇到零减一。把每个前缀差值第一次出现时的下标保留下来，再次出现时用下标差更新长度。

## 为什么成立

两个前缀差值相同，说明中间这一段净增量为零。对同一右端点，取最早出现位置可得到最长长度。

## Python 3 实现

```python
class Solution:
    def findMaxLength(self, nums):
        first = {0: -1}
        total = best = 0
        for i, x in enumerate(nums):
            total += 1 if x else -1
            start = first.setdefault(total, i)
            if i - start > best:
                best = i - start
        return best
```

时间为 期望 O(n)，辅助空间为 O(n)。

## 边界与验证

把空前缀记作下标负一，避免漏掉从数组开头起的答案。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 哈希表 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
