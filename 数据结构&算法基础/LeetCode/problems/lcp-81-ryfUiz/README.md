# LCP 81. 与非的谜题

[力扣中国站原题](https://leetcode.cn/problems/ryfUiz/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

数组支持单点修改和多轮顺序与非运算，求所有运算结果的异或。

## 线段树合成逐位布尔函数，重复次数只看奇偶

各二进制位独立变化，因此一段数组的作用可用输入全零与全一时的输出描述。用线段树维护先左后右的函数复合。某位经过一轮后只可能恒为零、恒为一、保持原值或翻转。

## 为什么成立

对任意正轮数，常量函数第一轮后不再变，恒等函数始终不变，取反函数每两轮抵消。因此奇数轮只需应用一次根函数，偶数轮应用两次。u 是 q 次操作中的修改数，整数至多 30 位。

## Python 3 实现

```python
class Solution:
    def getNandResult(self, k, arr, operations):
        mask = (1 << k) - 1
        size = 1 << (len(arr) - 1).bit_length()
        zero = [0] * (size * 2)
        one = [mask] * (size * 2)

        def pull(i):
            a = i * 2
            b = a + 1
            toggle = zero[b] ^ one[b]
            zero[i] = zero[b] ^ (zero[a] & toggle)
            one[i] = zero[b] ^ (one[a] & toggle)

        for i, x in enumerate(arr, size):
            zero[i], one[i] = mask, mask ^ x
        for i in range(size - 1, 0, -1):
            pull(i)
        ans = 0
        for op, x, y in operations:
            if not op:
                pos = size + x
                one[pos] = mask ^ y
                pos >>= 1
                while pos:
                    pull(pos)
                    pos >>= 1
            else:
                a, b = zero[1], one[1]
                value = a ^ (y & (a ^ b))
                if x % 2 == 0:
                    value = a ^ (value & (a ^ b))
                ans ^= value
        return ans
```

时间为 O(n+q+u log n)，辅助空间为 O(n)。

## 边界与验证

补齐到二次幂的空叶子应是恒等函数。求非时用 k 位掩码异或，避免 Python 无界补码带来额外高位。

本地通过 2 组公开输入和 120 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
