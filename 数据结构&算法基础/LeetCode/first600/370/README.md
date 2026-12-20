# 370. 区间加法

中等 · 算法 · [原题](https://leetcode.cn/problems/range-addition/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../369/README.md) · [下一题](../371/README.md)

对初始全零数组执行多次闭区间加法，返回最终值。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0300-0399/0370.Range%20Addition/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 用差分端点表示整段增量

在区间左端登记增量，在右端之后登记相反数。所有更新结束后从左到右计算一次前缀和。

### 为什么成立

前缀在经过左端时纳入增量，在越过右端时抵消该增量，因此每次操作恰好影响指定范围。多个操作可直接叠加。

时间复杂度为 `O(n+q)`，辅助空间为 `O(n)`。

### 边界条件

更新到最后一项时不写越界的抵消项。负增量同样成立。

### Python 3

```python
from itertools import accumulate


class Solution:
    def getModifiedArray(self, length, updates):
        diff = [0] * length
        for l, r, v in updates:
            diff[l] += v
            if r + 1 < length:
                diff[r + 1] -= v
        return list(accumulate(diff))
```

## C++ 与 Java 的实现细节

每次区间更新只记左端的增量和右端之后的相反数。一次前缀累加即可恢复各位置净增量。k 次更新耗时 O(k+n)，复用输出数组，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> getModifiedArray(int length, vector<vector<int>>& updates) {
        vector<int> ans(length);
        for (auto& u : updates) {
            ans[u[0]] += u[2];
            if (u[1] + 1 < length) ans[u[1] + 1] -= u[2];
        }
        for (int i = 1; i < length; i++)
            ans[i] += ans[i - 1];
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int[] getModifiedArray(int length, int[][] updates) {
        int[] ans = new int[length];
        for (int[] u : updates) {
            ans[u[0]] += u[2];
            if (u[1] + 1 < length) ans[u[1] + 1] -= u[2];
        }
        for (int i = 1; i < length; i++)
            ans[i] += ans[i - 1];
        return ans;
    }
}
```

## 本地复核

Python 3 通过 180 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
