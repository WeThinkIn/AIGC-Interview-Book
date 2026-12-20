# LCR 081. 组合总和

[力扣中国站原题](https://leetcode.cn/problems/Ygoe9J/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

给定不同的正整数，每个数可重复使用，找和为目标的所有不同组合。

## 只沿不下降的候选下标搜索

候选排序后递归维护剩余目标。选中下标 j 时，下一层仍从 j 开始。当前数超过剩余目标时，后面更大的数也不可能选，直接停止这一层。

## 为什么成立

每种组合都能写成唯一的非降序列。下标不回退排除了换序重复，允许停在原下标则保留了重复选取。m 是候选数，T 是实际搜索节点数，Z 是结果中总元素数。第一项计入候选数组的排序成本。

## Python 3 实现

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

本地通过 3 组公开输入和 91 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
