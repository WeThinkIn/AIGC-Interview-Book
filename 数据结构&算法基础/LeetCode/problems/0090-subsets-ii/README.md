# 90. 子集 II

[力扣中国站原题](https://leetcode.cn/problems/subsets-ii/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/subsets-ii/submissions/764035978/)已核对 21/21 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 99.64%。 [查看同语言对比](../../官方判题.md)

枚举可能含重复元素的数组的全部不同子集。

## 重复值只扩展上一轮新增的子集

排序后顺序处理各项。第一次遇到某个值时扩展所有已有子集。该值连续出现时，只向上一轮新生成的子集追加一份。

## 为什么成立

同一个值第 r 次出现时，上一轮新增的子集恰好含有 r−1 份该值。只对它们追加就只产生 r 份的情况，其他份数已经全部存在。Z 为不同子集数量。

## Python 3 实现

```python
class Solution:
    def subsetsWithDup(self, nums: list[int]) -> list[list[int]]:
        nums.sort()
        answer = [[]]
        start = 0
        for i, value in enumerate(nums):
            old_size = len(answer)
            first = start if i and nums[i - 1] == value else 0
            for j in range(first, old_size):
                answer.append(answer[j] + [value])
            start = old_size
        return answer
```

时间为 O(n log n + n·Z) 上界，辅助空间为 O(n) 排序工作区，不含输出。

## 边界与验证

保存旧列表长度后再追加，避免当前轮生成的结果被本轮再次使用。初始空集必须保留。

本地通过 2 组公开输入和 32 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数组 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
