# 1742. 盒子中小球的最大数量

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-balls-in-a-box/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

把连续编号的球按各位数字之和分盒，求最多的盒子里有多少个球。

## 按最高不同位批量统计数位和

计算小于某上界的各个数位和频次。从个位往上扫描，维护低位自由取值的和分布。枚举当前位小于上界同位的取值，配上相同的高位和自由的低位。

## 为什么成立

任意低于上界的数都恰有一个最高不同位，因此每个数恰好计入一次。低位增加一位时将零到九依次加入原分布即可。两份前缀频次相减便得到闭区间统计。

## Python 3 实现

```python
class Solution:
    def countBalls(self, lowLimit, highLimit):
        def prefix(n):
            freq = [0] * 55
            base = 0
            counts = [1]
            for d in range(len(str(n))):
                digit = n % 10
                n //= 10
                base = sum(map(int, str(n)))
                for i in range(digit):
                    for j, c in enumerate(counts):
                        freq[base + i + j] += c
                new = [0] * (len(counts) + 9)
                for j, c in enumerate(counts):
                    for i in range(10):
                        new[i + j] += c
                counts = new
            return freq

        return max(x - y for x, y in zip(prefix(highLimit + 1), prefix(lowLimit)))
```

时间为 O(D²)，D 为十进制位数，基数固定，辅助空间为 O(D)。

## 边界与验证

前导零不影响数位和。题中编号至多六位，保留零到五十四的桶足够。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 数学 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
