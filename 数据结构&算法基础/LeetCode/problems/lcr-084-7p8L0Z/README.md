# LCR 084. 全排列 II

[力扣中国站原题](https://leetcode.cn/problems/7p8L0Z/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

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

## 边界与验证

保存答案时必须复制当前路径。若直接记录列表引用，后续弹栈会清空已经保存的答案。

本地通过 2 组公开输入和 32 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
