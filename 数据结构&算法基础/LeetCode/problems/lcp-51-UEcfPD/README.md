# LCP 51. 烹饪料理

[力扣中国站原题](https://leetcode.cn/problems/UEcfPD/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

每种料理最多制作一次，在不超过材料库存且满足饱腹要求时求最大美味度。

## 逐道选择并回溯五种食材余量

对每道菜先搜索不选的分支，再检查现有材料是否足够，满足时扣除用量并搜索选择分支。到达末尾后只更新达到饱腹要求的方案。

## 为什么成立

任意菜品子集都对应唯一的一串选择。库存不足的分支继续选菜也无法弥补缺口，可以直接剪掉，留下的可行分支完整覆盖所有菜单。

## Python 3 实现

```python
class Solution:
    def perfectMenu(self, materials, cookbooks, attribute, limit):
        best = -1

        def search(i, taste, full):
            nonlocal best
            if i == len(cookbooks):
                if full >= limit and taste > best:
                    best = taste
                return
            search(i + 1, taste, full)
            req = cookbooks[i]
            if all(x >= y for x, y in zip(materials, req)):
                for j, v in enumerate(req):
                    materials[j] -= v
                search(i + 1, taste + attribute[i][0], full + attribute[i][1])
                for j, v in enumerate(req):
                    materials[j] += v

        search(0, 0, 0)
        return best
```

时间为 O(2ⁿ)，食材种类固定为五，辅助空间为 O(n)。

## 边界与验证

选择分支返回后要恢复五种材料的数量。无解初值为 −1，以区分美味度恰好为零的合法方案。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 回溯 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
