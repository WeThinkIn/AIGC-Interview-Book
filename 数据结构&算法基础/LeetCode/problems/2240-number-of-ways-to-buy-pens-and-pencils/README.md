# 2240. 买钢笔和铅笔的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-buy-pens-and-pencils/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

用有限预算购买两种单价固定的文具，求所有不超预算的非负整数数量组合数。

## 把购买方案转成整除和并交换求和方向

把第一种文具的购买数量从多到少排列，剩余金额组成首项 b、公差 a、长度 n 的等差数列。每项除以第二种单价 m 向下取整再加一。先提出 a 和 b 中整除 m 的部分，余下部分交换格点计数的方向。

## 为什么成立

余项统计 0≤i<n、1≤j 且 mj≤ai+b 的整数点。令 an+b=qm+r，反向编号 t=q−j 后，每一列恰有向下取整的 (mt+r)/a 个点。于是把长度换为 q、首项换成 r，并交换分母和公差即可，分母按欧几里得算法递减。

## Python 3 实现

```python
class Solution:
    def waysToBuyPensPencils(self, total, cost1, cost2):
        a, m = cost1, cost2
        n, b = divmod(total, a)
        n += 1
        ans = n
        while True:
            q, a = divmod(a, m)
            ans += q * n * (n - 1) // 2
            q, b = divmod(b, m)
            ans += q * n
            end = a * n + b
            if end < m:
                return ans
            n, b = divmod(end, m)
            a, m = m, a
```

时间为 O(log(max(cost1,cost2)+1))，辅助空间为 O(1)。

## 边界与验证

每项先加一以包括第二种文具买零支。余项小于一个分母时立即停止，所以不会用零作除数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
