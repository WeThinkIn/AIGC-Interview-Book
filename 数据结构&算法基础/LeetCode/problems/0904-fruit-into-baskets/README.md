# 904. 水果成篮

[力扣中国站原题](https://leetcode.cn/problems/fruit-into-baskets/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

在一排水果中找出至多含两种类型的最长连续区间。

## 记录末尾连续同类水果的长度

保留最近两种类型、合法后缀长度及最后同种水果的连续长度。第三种水果出现时，只保留末尾相同类型的整段和新水果。

## 为什么成立

引入第三种类型后，跨过最后同类段的起点就会包含三类，无法保留更多。若新水果属于已有类型，则整个合法后缀都能扩展。

## Python 3 实现

```python
class Solution:
    def totalFruit(self, fruits):
        last = -1
        before = -1
        run = size = best = 0
        for fruit in fruits:
            if fruit == last:
                run += 1
                size += 1
            else:
                size = size + 1 if fruit == before else run + 1
                before, last = last, fruit
                run = 1
            if size > best:
                best = size
        return best
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

类型编号非负，负一可用作未出现的标记。只有一种水果时答案就是总长。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
