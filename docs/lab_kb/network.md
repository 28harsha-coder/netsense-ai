# Lab Network

The lab network is split into VLANs: VLAN 10 for staff, VLAN 20 for interns and incubatees, VLAN 30 for servers and VLAN 99 for management. Interns cannot reach the management VLAN.

Wi-Fi access for workshops uses the guest SSID with a captive portal. Guest devices get internet only and cannot reach lab servers.

If your machine has no network, first check the cable and run `ip a` to confirm you received an address from DHCP. If you have a 169.254.x.x address, DHCP failed; report it to the lab engineer with your switch port number.

Traffic between VLANs passes through the firewall. NetSense AI monitors flow logs from the firewall and flags port scans, brute-force logins, DDoS patterns and unusual large uploads.

To request a firewall port opening for a project server, raise a ticket with the source, destination, port, protocol and justification.
