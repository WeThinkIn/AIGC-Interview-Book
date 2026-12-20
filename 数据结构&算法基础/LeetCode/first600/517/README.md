# 517. 超级洗衣机

困难 · 算法 · [原题](https://leetcode.cn/problems/super-washing-machines/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../516/README.md) · [下一题](../518/README.md)

每轮每台机器至多向相邻机器送一件衣服，求所有机器等量的最少轮数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/super-washing-machines/submissions/764053347/) | 120/120 | 3 ms | 82.35% | 19.9 MB | 61.76% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 由跨边流量与单点外送量确定轮数

累加各机器相对平均值的差额。前缀差的绝对值是这条分界线必须传递的件数，再与单台机器的正盈余一起取最大值。

### 为什么成立

每条边每轮向指定方向至多过一件，向两边分发的机器每轮也只能送一件，得到两个下界。按净流方向安排发送，单出口机器在最后所需的若干轮连续发送，双出口的源头任意安排各件的去向。对中转机器，若还要连续发 t 轮，唯一上游最多还有 t 件没送到。它此时的库存等于平均量加 t 减去未收件数，至少有平均量那么多。只要有衣物需要移动，平均量就至少为一，因此这个安排可行。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

总数不能整除时无解。缺衣机器可以两边同时接收，单点下界取正盈余，不对它取绝对值。

### Python 3

```python
class Solution:
    def findMinMoves(self, machines):
        avg, r = divmod(sum(machines), len(machines))
        if r:
            return -1
        flow = answer = 0
        for count in machines:
            extra = count - avg
            flow += extra
            answer = max(answer, abs(flow), extra)
        return answer
```

## C++ 与 Java 的实现细节

前缀总量与目标总量的差值决定有多少衣服必须穿过每条边。每台机器每轮只能送出一件，还需考虑单点正盈余。两侧并行传递时这两种瓶颈的最大值决定答案。时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int findMinMoves(vector<int>& machines) {
        int sum = 0, n = machines.size();
        for (int x : machines)
            sum += x;
        if (sum % n != 0) return -1;
        int flow = 0, best = 0;
        for (int x : machines) {
            int extra = x - sum / n;
            flow += extra;
            best = max(best, max(extra, abs(flow)));
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int findMinMoves(int[] machines) {
        int sum = 0, n = machines.length;
        for (int x : machines)
            sum += x;
        if (sum % n != 0) return -1;
        int flow = 0, best = 0;
        for (int x : machines) {
            int extra = x - sum / n;
            flow += extra;
            best = Math.max(best, Math.max(extra, Math.abs(flow)));
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 3 + 22 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
