# 46. 全排列

[中国站原题](https://leetcode.cn/problems/permutations/) · 回溯 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/permutations/submissions/764029178/)已核对 26/26 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.5 MB，击败 12.80%。 [查看同语言对比](../../官方判题.md)

给定互不相同的数字，列出所有排列。

## 交换一个候选到当前位置再递归

递归深度 start 表示前 start 个位置已经确定。依次把未使用区间中的每个值交换到 start，递归填下一位，返回后交换复原。

## 为什么成立

每个排列的当前位只有一种选择能与它匹配，对剩余位置重复这个推理，就得到覆盖全部排列且没有重复的搜索树。叶节点复制 n 个元素构成输出。

## Python 3

```python
class Solution:
    def permute(self, nums):
        result = []

        def visit(start):
            if start == len(nums):
                result.append(nums.copy())
                return
            for j in range(start, len(nums)):
                nums[start], nums[j] = nums[j], nums[start]
                visit(start + 1)
                nums[start], nums[j] = nums[j], nums[start]

        visit(0)
        return result
```

时间为 O(n·n!)，辅助空间为 O(n) 不含输出。

## 边界与验证

加入结果时需要复制列表。若保存同一个可变列表的引用，最后所有结果都会被后续交换改写。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 实现 Trie (前缀树)](../0208-implement-trie-prefix-tree/README.md) · [下一题 · 子集](../0078-subsets/README.md)
