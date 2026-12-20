# 2115. 从给定原材料中找到所有可以做出的菜

[力扣中国站原题](https://leetcode.cn/problems/find-all-possible-recipes-from-given-supplies/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

允许已做好的菜充当其他菜的原料，求初始供应下能完成的全部菜谱。

## 从已有原料出发逐项消去菜谱依赖

记录每种材料被哪些菜谱使用，每道菜还有多少配料未知。先将原有供应放入队列，每当某种原料可用，就减少相关菜谱的未满足计数，清零时加入队列。

## 为什么成立

只有全部配料都已可用才会推出一道菜，因此产生的菜必定可做。任何有合法制作顺序的菜，都能在其全部前置项目出队后进入队列，不会漏掉。

## Python 3 实现

```python
from collections import defaultdict


class Solution:
    def findAllRecipes(self, recipes, ingredients, supplies):
        needed = defaultdict(list)
        left = []
        for i, row in enumerate(ingredients):
            left.append(len(row))
            for name in row:
                needed[name].append(i)
        ready = supplies.copy()
        for name in ready:
            for i in needed.get(name, ()):
                left[i] -= 1
                if left[i] == 0:
                    ready.append(recipes[i])
        return ready[len(supplies) :]
```

时间为 O(R+I+S) 期望，I 为配料条目数，辅助空间为 O(R+I+S)。

## 边界与验证

缺少来源的配料不会被激活。只有环内互相依赖、没有外部起点的菜无法制作。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图 · 拓扑排序 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
