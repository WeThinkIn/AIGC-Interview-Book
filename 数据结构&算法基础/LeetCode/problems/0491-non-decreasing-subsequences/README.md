# 491. 非递减子序列

[力扣中国站原题](https://leetcode.cn/problems/non-decreasing-subsequences/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/non-decreasing-subsequences/submissions/764052111/)已核对 58/58 个用例。运行时间 18 ms，击败 **69.73%**，内存 25.2 MB，击败 9.18%。 [查看同语言对比](../../官方判题.md)

列出长度至少为二的所有不同非递减子序列。

## 同层按值去重的子序列回溯

固定已选前缀，从后方依次寻找不小于末尾的元素。同一递归层中，相同值只在第一次出现时展开。

## 为什么成立

前缀相同且下一值相同时，使用更早的位置能够保留更长的后缀，因此涵盖所有较晚选法。每层按值去重便不会重复输出同一个数值序列。

## Python 3 实现

```python
class Solution:
    def findSubsequences(self, nums):
        out = []
        path = []

        def visit(start):
            if len(path) >= 2:
                out.append(path[:])
            used = set()
            for i in range(start, len(nums)):
                x = nums[i]
                if x in used or (path and x < path[-1]):
                    continue
                used.add(x)
                path.append(x)
                visit(i + 1)
                path.pop()

        visit(0)
        return out
```

时间为 O(n·2ⁿ)，辅助空间为 O(n²)，不计输出。

## 对照实现 · 按末尾值扩展不同序列集合

从只含空序列的集合开始。每读一个数，从末项不超过它的已有序列生成新序列，批量加入集合。

每个非递减子序列可以按是否使用当前位置分成两类。未使用的保留在原集合，使用的由合法前缀追加当前数得到，元组集合自动合并相同结果。

时间为 O(n²·2ⁿ) 上界，辅助空间为 O(n·2ⁿ)。必须先生成本轮候选再更新集合，防止一个下标被重复使用。最终排除空串和单项。

```python
class Solution:
    def findSubsequences(self, nums):
        seq = {()}
        for x in nums:
            seq.update([p + (x,) for p in seq if not p or p[-1] <= x])
        return [list(p) for p in seq if len(p) > 1]
```

## 边界与验证

去重集合只在同一层生效。进入下一层后仍可继续选择同值元素。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
