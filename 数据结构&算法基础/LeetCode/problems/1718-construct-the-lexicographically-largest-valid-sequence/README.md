# 1718. 构建字典序最大的可行序列

[力扣中国站原题](https://leetcode.cn/problems/construct-the-lexicographically-largest-valid-sequence/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

数字一出现一次，其余数字各出现两次且两位置距离等于该数字，构造字典序最大的可行序列。

## 从左侧空位按数字降序回溯

每轮定位最早的空格，从尚未使用的最大数字开始尝试，一次填好两个指定位置。若后续无解则撤销并试更小数字。

## 为什么成立

最早空位若由某数字填入，它必是尚未放置的第一份，另一份的位置被距离唯一确定。按数字降序搜索即按字典序从大到小遍历可行前缀，第一个完整答案最优。

## Python 3 实现

```python
class Solution:
    def constructDistancedSequence(self, n):
        length = 2 * n - 1
        out = [0] * length

        def dfs(i, free):
            while i < length and out[i]:
                i += 1
            if i == length:
                return True
            options = free
            while options:
                x = options.bit_length() - 1
                bit = 1 << x
                options -= bit
                j = i + x if x > 1 else i
                if j < length and not out[j]:
                    out[i] = out[j] = x
                    if dfs(i + 1, free ^ bit):
                        return True
                    out[i] = out[j] = 0
            return False

        dfs(0, (1 << (n + 1)) - 2)
        return out
```

时间为 O(n·n!) 保守上界，辅助空间为 O(n)。

## 边界与验证

数字一只放一个位置。配对位置必须在范围内且尚未被占用。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
