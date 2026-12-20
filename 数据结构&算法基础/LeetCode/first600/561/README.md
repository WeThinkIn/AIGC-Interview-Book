# 561. 数组拆分

简单 · 算法 · [原题](https://leetcode.cn/problems/array-partition/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../560/README.md) · [下一题](../562/README.md)

将偶数个整数两两配对，最大化每对较小值之和。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/array-partition/submissions/764147869/) | 85/85 | 25 ms | 76.09% | 21.2 MB | 80.16% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 升序排列后相邻配对

排序后将相邻的两个数成对，累加下标为偶数的项。

### 为什么成立

把最大的数和次大的数配成一组总不会变差。若原来它们分别搭配较小的 a、b，调整后贡献为次大值加上 a、b 中较小者，至少等于 a+b。对剩下的数重复即可。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)`。

### 边界条件

结论对负数和重复值也成立。排序副本使原数组保持不变。

### Python 3

```python
class Solution:
    def arrayPairSum(self, nums):
        return sum(sorted(nums)[::2])
```

## C++ 与 Java 的实现细节

升序后相邻配对，每对前一个数贡献到答案。根据固定值域做计数排序，记录已经处理的元素数的奇偶性，直接算出当前值应取几次。值域宽度 U=20001，时间 O(n+U)，空间 O(U)。

### C++

```cpp
class Solution {
public:
    int arrayPairSum(vector<int>& nums) {
        int count[20001] = {};
        for (int x : nums)
            ++count[x + 10000];
        int ans = 0, skip = 0;
        for (int i = 0; i <= 20000; i++) {
            int c = count[i];
            ans += ((c + 1 - skip) / 2) * (i - 10000);
            skip = (skip + c) & 1;
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    public int arrayPairSum(int[] nums) {
        int[] count = new int[20001];
        for (int x : nums)
            ++count[x + 10000];
        int ans = 0, skip = 0;
        for (int i = 0; i <= 20000; i++) {
            int c = count[i];
            ans += ((c + 1 - skip) / 2) * (i - 10000);
            skip = (skip + c) & 1;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
