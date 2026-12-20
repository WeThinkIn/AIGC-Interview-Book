# 39. 组合总和

[中国站原题](https://leetcode.cn/problems/combination-sum/) · 回溯 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/combination-sum/submissions/764029317/)已核对 160/160 个用例。运行时间 3 ms，击败 **92.46%**，内存 19.3 MB，击败 76.21%。 [查看同语言对比](../../官方判题.md)

给定不同的正整数，每个数可重复使用，找和为目标的所有不同组合。

## 只沿不下降的候选下标搜索

候选排序后递归维护剩余目标。选中下标 j 时，下一层仍从 j 开始。当前数超过剩余目标时，后面更大的数也不可能选，直接停止这一层。

## 为什么成立

每种组合都能写成唯一的非降序列。下标不回退排除了换序重复，允许停在原下标则保留了重复选取。m 是候选数，T 是实际搜索节点数，Z 是结果中总元素数。第一项计入候选数组的排序成本。

## Python 3

```python
class Solution:
    def combinationSum(self, candidates, target):
        candidates.sort()
        path, result = [], []

        def search(start, remaining):
            if not remaining:
                result.append(path.copy())
                return
            for j in range(start, len(candidates)):
                x = candidates[j]
                if x > remaining:
                    break
                path.append(x)
                search(j, remaining - x)
                path.pop()

        search(0, target)
        return result
```

时间为 O(m log m + m·T + Z) 上界，辅助空间为 O(m + target/min(candidates))。

## 边界与验证

若下一层从 j+1 开始会漏掉重复使用同一个数的答案。正数条件保证递归深度不超过目标除以最小候选值。

本地已核对 3 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 电话号码的字母组合](../0017-letter-combinations-of-a-phone-number/README.md) · [下一题 · 括号生成](../0022-generate-parentheses/README.md)
