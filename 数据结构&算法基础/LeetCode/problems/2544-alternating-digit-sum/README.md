# 2544. 交替数字和

[力扣中国站原题](https://leetcode.cn/problems/alternating-digit-sum/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

从最高位开始交替加减各个十进制数字，求结果。

## 从个位反向折叠交替和

从个位向前读，每得到一位，就用它减去已经算好的低位交替和。

## 为什么成立

在已有数字串前添一位时，所有旧数字的正负号都翻转，恰好对应一次整体取反。

## Python 3 实现

```python
class Solution:
    def alternateDigitSum(self, n):
        v = 0
        while n:
            n, d = divmod(n, 10)
            v = d - v
        return v
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

无须提前判断位数奇偶，内部的零也会翻转符号。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
