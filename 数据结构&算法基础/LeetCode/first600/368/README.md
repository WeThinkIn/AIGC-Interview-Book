# 368. 最大整除子集

中等 · 算法 · [原题](https://leetcode.cn/problems/largest-divisible-subset/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../367/README.md) · [下一题](../369/README.md)

从互异正整数中选出尽量多的数，使任意两个数中一个都能整除另一个。

Python 3 推荐先看[基础解](main.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/largest-divisible-subset/submissions/764046032/) | 49/49 | 187 ms | 34.03% | 19.3 MB | 59.69% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/largest-divisible-subset/submissions/764146456/) | 49/49 | 195 ms | 24.48% | 19.2 MB | 77.60% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 整除关系上的最长链与前驱记录

将数组升序排列。对每个数检查所有较小因子，用其中最长的链延长一位，并记下所选前驱。从最长链的末尾逆向恢复。

### 为什么成立

整除关系具有传递性，只要较小链的末项能整除当前数，链上所有数都能整除它。任一合法子集按升序排列也一定是这样的链。

时间复杂度为 `O(n²)`，辅助空间为 `O(n)`。

### 边界条件

出现多个同长最优答案时保留任意一条即可。排序会改写数组。

### Python 3 · 基础解

```python
class Solution:
    def largestDivisibleSubset(self, nums):
        nums.sort()
        n = len(nums)
        size = [1] * n
        prev = [-1] * n
        best = 0
        for i, x in enumerate(nums):
            for j in range(i):
                if size[j] >= size[i] and x % nums[j] == 0:
                    size[i] = size[j] + 1
                    prev[i] = j
            if size[i] > size[best]:
                best = i
        path = []
        while best >= 0:
            path.append(nums[best])
            best = prev[best]
        return path[::-1]
```

## 逆序寻找整除前驱并利用已知最长链提前停止

把元素从小到大排列，从相邻的较小元素开始向前找整除前驱。达到此前最长链长度加一时，直接确定当前状态。

整除关系具有传递性，任意合法子集排序后都形成一条链。任何以当前元素结尾的链，删去末项都不能长于此前的最优链，所以达到上界后不必再搜索。

时间为 O(n²)，辅助空间为 O(n)。仅有一个元素或没有可整除的数对时，返回单元素链。答案不唯一，可按从大到小的顺序输出。

### Python 3 · 对照解

```python
class Solution:
    def largestDivisibleSubset(self, nums):
        nums.sort()
        size = [1] * len(nums)
        prev = [-1] * len(nums)
        best = 0
        for i, x in enumerate(nums):
            for j in range(i - 1, -1, -1):
                if size[j] >= size[i] and x % nums[j] == 0:
                    size[i] = size[j] + 1
                    prev[i] = j
                    if size[i] > size[best]:
                        break
            if size[i] > size[best]:
                best = i
        out = []
        while best >= 0:
            out.append(nums[best])
            best = prev[best]
        return out
```

## C++ 与 Java 的实现细节

先把正整数升序排序。整除关系具有传递性，因此只需检查新元素与候选链尾。记录最优前驱，最后从最长链尾还原。时间 O(n²)，辅助空间 O(n)，会重排输入。

### C++

```cpp
class Solution {
public:
    vector<int> largestDivisibleSubset(vector<int>& nums) {
        sort(nums.begin(), nums.end());
        int n = nums.size();
        vector<int> len(n), parent(n), ans;
        int last = 0;
        for (int i = 0; i < n; i++) {
            len[i] = 1;
            parent[i] = -1;
            for (int j = i - 1; j >= 0; j--)
                if (len[j] + 1 > len[i] && nums[i] % nums[j] == 0) {
                    len[i] = len[j] + 1;
                    parent[i] = j;
                }
            if (len[i] > len[last]) last = i;
        }
        for (int p = last; p >= 0; p = parent[p])
            ans.push_back(nums[p]);
        return ans;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> largestDivisibleSubset(int[] nums) {
        Arrays.sort(nums);
        int n = nums.length;
        int[] len = new int[n], parent = new int[n];
        int last = 0;
        for (int i = 0; i < n; i++) {
            len[i] = 1;
            parent[i] = -1;
            for (int j = i - 1; j >= 0; j--)
                if (len[j] + 1 > len[i] && nums[i] % nums[j] == 0) {
                    len[i] = len[j] + 1;
                    parent[i] = j;
                }
            if (len[i] > len[last]) last = i;
        }
        List<Integer> ans = new ArrayList<>();
        for (int p = last; p >= 0; p = parent[p])
            ans.add(nums[p]);
        return ans;
    }
}
```

## 本地复核

基础解 通过 2 + 75 组、对照解 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
