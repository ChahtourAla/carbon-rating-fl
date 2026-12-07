// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "forge-std/Test.sol";
import {DeploySelectorFactory} from "../../script/deployments/selectors/SelectorFactory.s.sol";

contract SelectorFactoryRestartTest is Test {
    function testStaleAddressWithoutCodeIsNotDeployed() public {
        vm.setEnv("SELECTOR_FACTORY", "0x0000000000000000000000000000000000001234");
        DeploySelectorFactory script = new DeploySelectorFactory();
        assertFalse(script.isDeployed());
    }

    function testAddressWithCodeIsDeployed() public {
        vm.setEnv("SELECTOR_FACTORY", "0x0000000000000000000000000000000000001234");
        vm.etch(address(0x1234), hex"60006000");
        DeploySelectorFactory script = new DeploySelectorFactory();
        assertTrue(script.isDeployed());
    }
}
