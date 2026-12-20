# LCR 083. 全排列

[力扣中国站原题](https://leetcode.cn/problems/VvJkup/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

给定互不相同的数字，列出所有排列。

## 交换一个候选到当前位置再递归

递归深度 start 表示前 start 个位置已经确定。依次把未使用区间中的每个值交换到 start，递归填下一位，返回后交换复原。

## 为什么成立

每个排列的当前位只有一种选择能与它匹配，对剩余位置重复这个推理，就得到覆盖全部排列且没有重复的搜索树。叶节点复制 n 个元素构成输出。

## Python 3 实现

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

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
