# LCR 132. 砍竹子 II

[力扣中国站原题](https://leetcode.cn/problems/jian-sheng-zi-ii-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

长度较大的竹子至少切成两段，求最大乘积对指定模数的余数。

## 按最优分段规则构造乘积，再做模幂运算

尽量切出三，余二时保留二，余一时拿回一个三改为四。使用三参数 pow 计算三的幂对模数的余数。

## 为什么成立

长度至少为五时拆出三会使乘积增大，三个二调整成两个三也会增加乘积。因此最优组合只取决于长度对三的余数。最优结构确定后才进入模运算。

## Python 3 实现

```python
class Solution:
    def cuttingBamboo(self, bamboo_len):
        if bamboo_len <= 3:
            return bamboo_len - 1
        q, r = divmod(bamboo_len, 3)
        mod = 1000000007
        return pow(3, q - (r == 1), mod) * (1, 4, 2)[r] % mod
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

取模后的值不保留原来的大小关系，不能比较候选方案的余数来判断哪个乘积更大。

本地通过 1 组公开输入和 71 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
