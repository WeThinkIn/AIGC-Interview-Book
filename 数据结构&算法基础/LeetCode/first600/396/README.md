# 396. 旋转函数

中等 · 算法 · [原题](https://leetcode.cn/problems/rotate-function/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../395/README.md) · [下一题](../397/README.md)

数组循环右移不同次数后，以各下标为权计算总和，求其最大值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/rotate-function/submissions/764047514/) | 59/59 | 114 ms | 99.21% | 30.6 MB | 63.78% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从相邻右移的差值更新加权和

先求未旋转的加权和与元素总和。每次右移将加权和加上总和，再减去 n 倍本次移到首位的元素。

### 为什么成立

普通元素的下标都增加一，末元素则从 n−1 变成零。若先给所有元素加一倍贡献，末元素会比真实结果多计 n 倍，减去即可。

时间复杂度为 `O(n)`，辅助空间为 `O(1)`。

### 边界条件

初始排列也参与比较。右移时依次回到首位的是原数组从尾向前的元素。

### Python 3

```python
class Solution:
    def maxRotateFunction(self, nums):
        n = len(nums)
        total = sum(nums)
        cur = sum(i * x for i, x in enumerate(nums))
        best = cur
        for i in range(n - 1, 0, -1):
            cur += total - n * nums[i]
            if cur > best:
                best = cur
        return best
```

## C++ 与 Java 的实现细节

向右旋转一格，所有元素的系数先加一，原末项的系数再减去 n。初始得分与总和算好后，每次旋转常数时间更新。使用 64 位中间值，时间 O(n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int maxRotateFunction(vector<int>& nums) {
        int n = nums.size();
        long long sum = 0, f = 0;
        for (int i = 0; i < n; i++) {
            sum += nums[i];
            f += (long long)i * nums[i];
        }
        long long ans = f;
        for (int j = n - 1; j > 0; j--) {
            f += sum - (long long)n * nums[j];
            ans = max(ans, f);
        }
        return (int)ans;
    }
};
```

### Java

```java
class Solution {
    public int maxRotateFunction(int[] nums) {
        int n = nums.length;
        long sum = 0, f = 0;
        for (int i = 0; i < n; i++) {
            sum += nums[i];
            f += (long) i * nums[i];
        }
        long ans = f;
        for (int j = n - 1; j > 0; j--) {
            f += sum - (long) n * nums[j];
            ans = Math.max(ans, f);
        }
        return (int) ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
