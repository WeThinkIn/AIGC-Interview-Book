# LCR 120. 寻找文件副本

[力扣中国站原题](https://leetcode.cn/problems/shu-zu-zhong-zhong-fu-de-shu-zi-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

长度为 n 的数组只含从 0 到 n−1 的编号，找任意一个重复编号。

## 让文件编号回到对应下标

查看当前位置 i 的值 v。若 v 恰好等于 i 就继续，否则检查下标 v 是否已经存放了 v。已存放说明重复，未存放就交换这两个位置。

## 为什么成立

每次交换至少让一个编号到达自己的固定位置，以后不会再移动它。若有重复值，第二个相同编号最终会碰到已经就位的第一个。

## Python 3 实现

```python
class Solution:
    def findRepeatDocument(self, documents):
        i = 0
        while i < len(documents):
            value = documents[i]
            if value == i:
                i += 1
            elif documents[value] == value:
                return value
            else:
                documents[i], documents[value] = documents[value], value
        return -1
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

此方法会改动原数组。交换后需再次检查当前位置，不能按交换次数直接递增下标。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
