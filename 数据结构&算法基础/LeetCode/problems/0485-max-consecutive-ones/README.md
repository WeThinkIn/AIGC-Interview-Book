# 485. 最大连续 1 的个数

[力扣中国站原题](https://leetcode.cn/problems/max-consecutive-ones/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/max-consecutive-ones/submissions/764051944/)已核对 45/45 个用例。运行时间 11 ms，击败 **87.23%**，内存 21.5 MB，击败 58.42%。 [查看同语言对比](../../官方判题.md)

求二进制数组中最长连续一的长度。

## 维护连续一的后缀长度

读到一时延长连续后缀，读到零时清零。每次延长后同步更新最大值。

## 为什么成立

当前位置为零时不存在以它结尾的全一段，为一时可将上一位置的最长后缀延长一位。枚举全部右端点即可取到最大值。

## Python 3 实现

```python
class Solution:
    def findMaxConsecutiveOnes(self, nums):
        ans = current = 0
        for v in nums:
            if v:
                current += 1
                if current > ans:
                    ans = current
            else:
                current = 0
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

全零数组答案为零。读到一时立即更新，末尾是最长段也不会遗漏。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
