# 47. 全排列 II

[力扣中国站原题](https://leetcode.cn/problems/permutations-ii/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0001-0100.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/permutations-ii/submissions/764041121/)已核对 33/33 个用例。运行时间 1 ms，击败 **96.58%**，内存 19 MB，击败 99.93%。 [查看同语言对比](../../官方判题.md)

生成包含重复元素的数组的所有不同排列。

## 每层按不同数值分支

先统计各个数的剩余份数。递归选择下一项时，只遍历不同的值。取走一份、递归，再恢复这一份。

## 为什么成立

同一层的每个选择对应唯一的下一项。所有剩余数量为正的值都会被尝试，因而每种合法排列都对应唯一一条路径。d 是不同值数，T 是搜索节点数，Z 是排列数。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def permuteUnique(self, nums: list[int]) -> list[list[int]]:
        left = Counter(nums)
        keys = tuple(left)
        path, result = [], []

        def visit():
            if len(path) == len(nums):
                result.append(path.copy())
                return
            for x in keys:
                if left[x]:
                    left[x] -= 1
                    path.append(x)
                    visit()
                    path.pop()
                    left[x] += 1

        visit()
        return result
```

时间为 O(d·T + n·Z)，辅助空间为 O(n) 不含输出。

## 对照实现 · 只在首个同值元素之前插入

每次引入一个值 x，在旧排列里依次试插。遇到第一个 x，允许在它之前插入，随后停止。

从任一新排列删除最左侧的 x，唯一确定它来自哪个旧排列以及插入位置。这个位置一定在允许区间内，所以既不重也不漏。

时间为 O(∑ kPₖ)，Pₖ 是前 k 个数的不同排列数，辅助空间为 O(max kPₖ)，计中间排列。若没有旧的 x，末尾也是合法插入点。逐层构造会同时持有两层排列。

```python
class Solution:
    def permuteUnique(self, nums):
        ans = [[]]
        for x in nums:
            nxt = []
            for row in ans:
                for i in range(len(row) + 1):
                    nxt.append(row[:i] + [x] + row[i:])
                    if i < len(row) and row[i] == x:
                        break
            ans = nxt
        return ans
```

## 边界与验证

保存答案时必须复制当前路径。若直接记录列表引用，后续弹栈会清空已经保存的答案。

本地通过 2 组公开输入和 32 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 回溯 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
