# LCR 158. 库存管理 II

[力扣中国站原题](https://leetcode.cn/problems/shu-zu-zhong-chu-xian-ci-shu-chao-guo-yi-ban-de-shu-zi-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

从库存编号中找出占比严格超过一半的商品编号。

## 抵消两件不同商品

维护当前候选和它尚未被抵消的件数。遇到相同编号就累加，不同编号就相互抵消。计数为零时，用下一个编号重新开始。

## 为什么成立

每次删除两个不同的编号，最多删去一个多数项，因此严格过半的编号在剩下的元素中仍占多数。最后未抵消的必是目标。

## Python 3 实现

```python
class Solution:
    def inventoryManagement(self, stock: list[int]) -> int:
        candidate = None
        count = 0
        for product in stock:
            if count == 0:
                candidate = product
            count += 1 if product == candidate else -1
        return candidate
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

题目保证存在多数项。若没有这个前提，最后还要再遍历一次检查候选的真实频数。

本地通过 1 组公开输入和 150 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 分治 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
